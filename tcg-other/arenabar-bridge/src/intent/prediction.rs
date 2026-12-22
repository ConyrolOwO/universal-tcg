//! CR 417.5, 437.1. A selection is never evidence of randomized bottom order.
use serde_json::Value;

#[derive(Clone, Debug)]
pub(crate) struct Prediction {
    pub(crate) prefix: Vec<u16>,
    pub(crate) kept: Vec<u16>,
    pub(crate) recycled: Vec<u16>,
    pub(crate) bottom: Option<Vec<u16>>,
}

fn distinct(items: &[u16]) -> bool {
    items
        .iter()
        .enumerate()
        .all(|(i, id)| !items[..i].contains(id))
}

// Unrelated bottom insertions cannot permute this block. Stop at a shuffle,
// a move involving the block, or any intervening inspection of its members.
// Dazzling Aurora explicitly reveals in deck order. Require the same command's
// complete reveal frame as well as the receipt, never just a selection list.
fn observed_order<'a>(
    actor: &str,
    ids: &[Value],
    after: impl IntoIterator<Item = &'a Value>,
    top_reveal: impl Fn(&Value) -> bool,
) -> Option<Vec<usize>> {
    let mut found = Vec::new();
    let mut events = after.into_iter().peekable();
    let touches = |values: &[Value]| values.iter().any(|id| ids.contains(id));
    while let Some(e) = events.next() {
        let p = &e["payload"];
        let kind = e["type"].as_str()?;
        match kind {
            "deckShuffled" | "cardsShuffled" | "setupSnapshotApplied" => return None,
            "cardsReclaimed" if touches(p["cardInstanceIds"].as_array()?) => return None,
            "cardMoved" | "cardExiled"
                if (p["fromZone"] == "mainDeck" || p["toZone"] == "mainDeck")
                    && ids.contains(&p["cardInstanceId"]) =>
            {
                return None;
            }
            "pausedFramePushed"
                if p["frame"]["displaySet"]
                    .as_array()
                    .is_some_and(|v| touches(v)) =>
            {
                return None;
            }
            "cardsDrawn" | "cardsRevealed" => (),
            _ => continue,
        }
        let observations = p["cardInstanceIds"].as_array()?;
        if p["playerId"] != actor {
            if touches(observations) {
                return None;
            }
            continue;
        }
        let reveal = kind == "cardsRevealed";
        if reveal {
            if !touches(observations) {
                continue;
            }
            let next = events.peek()?;
            let frame = &next["payload"]["frame"];
            if next["type"] != "pausedFramePushed"
                || next["commandId"] != e["commandId"].as_str()?
                || frame["displayVisibility"] != "reveal"
                || frame["displaySet"] != p["cardInstanceIds"]
                || frame["operatingPlayerId"] != actor
                || frame["resume"]["sourcePlayer"] != actor
                || !top_reveal(&frame["resume"]["sourceCard"])
            {
                return None;
            }
        } else if p["count"].as_u64()? as usize != observations.len() {
            return None;
        }
        for id in observations {
            if let Some(pos) = ids.iter().position(|x| x == id) {
                if found.contains(&pos) {
                    return None;
                }
                found.push(pos);
            } else if !found.is_empty() && found.len() != ids.len() {
                return None;
            }
        }
        if found.len() == ids.len() {
            return Some(found);
        }
        if reveal {
            return None;
        }
    }
    None
}

pub(super) fn read(
    cmd: &Value,
    frame: &Value,
    span: &[Value],
    after: &[Value],
    cards: &crate::CardMap,
    entity: impl Fn(&Value) -> Option<u16>,
) -> Option<Prediction> {
    let p = &cmd["payload"];
    let actor = cmd["issuedBy"].as_str()?;
    let ids = p["targetIds"].as_array()?;
    let remaining = p["orderedRemainingIds"].as_array()?;
    let display = frame["displaySet"].as_array()?;
    let mut chosen = span.iter().filter(|e| e["type"] == "targetsChosen");
    let answer = &chosen.next()?["payload"];
    if frame["displayVisibility"] != "peek"
        || frame["batchMode"] != true
        || frame["operatingPlayerId"] != actor
        || frame["resume"]["sourcePlayer"] != actor
        || frame["candidateSet"] != frame["displaySet"]
        || frame["minSelections"] != 0
        || frame["maxSelections"].as_u64()? as usize != display.len()
        || answer["frameId"] != p["frameId"]
        || answer["by"] != actor
        || answer["targetIds"] != p["targetIds"]
        || chosen.next().is_some()
        || span.iter().any(|e| e["commandId"] != cmd["commandId"])
        || !span
            .iter()
            .any(|e| e["type"] == "pausedFramePopped" && e["payload"]["frameId"] == p["frameId"])
    {
        return None;
    }
    let prefix = display.iter().map(&entity).collect::<Option<Vec<_>>>()?;
    let kept = remaining.iter().map(&entity).collect::<Option<Vec<_>>>()?;
    let selected = ids.iter().map(&entity).collect::<Option<Vec<_>>>()?;
    if !distinct(&prefix)
        || !distinct(&selected)
        || !distinct(&kept)
        || kept.len() + selected.len() != prefix.len()
        || prefix
            .iter()
            .any(|id| selected.contains(id) == kept.contains(id))
    {
        return None;
    }
    let mut receipts = Vec::new();
    for e in span.iter().filter(|e| e["type"] == "cardsReclaimed") {
        let payment = &e["payload"];
        if payment["playerId"] != actor || payment["fromZone"] != "mainDeck" {
            return None;
        }
        receipts.extend(
            payment["cardInstanceIds"]
                .as_array()?
                .iter()
                .map(&entity)
                .collect::<Option<Vec<_>>>()?,
        );
    }
    if receipts.len() != selected.len()
        || !distinct(&receipts)
        || receipts.iter().any(|x| !selected.contains(x))
    {
        return None;
    }
    let recycled = prefix
        .iter()
        .copied()
        .filter(|id| selected.contains(id))
        .collect::<Vec<_>>();
    let bottom = if selected.len() < 2 {
        Some(recycled.clone())
    } else {
        let last = span.iter().rposition(|e| e["type"] == "cardsReclaimed")?;
        let order = observed_order(actor, ids, span[last + 1..].iter().chain(after), |card| {
            cards
                .resolve(card)
                .is_some_and(|(id, _)| cards.slug(id) == "riftbound:dazzling-aurora")
        });
        order.map(|v| v.into_iter().map(|n| selected[n]).collect())
    };
    Some(Prediction {
        prefix,
        kept,
        recycled,
        bottom,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn rb_bridge_037_requires_complete_physical_evidence_without_intervening_reorder() {
        let ids = [json!("x"), json!("y")];
        let draw = |id: &str| json!({"type":"cardsDrawn","payload":{"playerId":"a","count":1,"cardInstanceIds":[id]}});
        let check = |events: &[Value]| observed_order("a", &ids, events, |_| false);
        let other = json!({"type":"cardsReclaimed","payload":{"cardInstanceIds":["w"]}});
        assert_eq!(check(&[other, draw("x"), draw("y")]), Some(vec![0, 1]));
        let reveal = json!({"type":"cardsRevealed","commandId":"z","payload":{"playerId":"a","cardInstanceIds":["x"]}});
        let frame = json!({"type":"pausedFramePushed","commandId":"z","payload":{"frame":{
            "resume":{"sourcePlayer":"a"},"displaySet":["x"],"displayVisibility":"reveal","operatingPlayerId":"a"}}});
        let proof = [draw("y"), reveal, frame];
        assert_eq!(
            observed_order("a", &ids, &proof, |_| true),
            Some(vec![1, 0])
        );
        assert_eq!(check(&proof), None);
        assert_eq!(check(&[]), None);
        assert_eq!(check(&[draw("x")]), None);
        assert_eq!(check(&[draw("y"), draw("x")]), Some(vec![1, 0]));
        assert_eq!(check(&[draw("x"), draw("x")]), None);
        assert_eq!(
            check(&[draw("x"), json!({"type":"cardsReclaimed"}), draw("y")]),
            None
        );
        assert_eq!(
            check(&[
                json!({"type":"cardsRevealed","payload":{"playerId":"a","cardInstanceIds":["y"]}}),
                draw("x"),
                draw("y")
            ]),
            None
        );
    }
}

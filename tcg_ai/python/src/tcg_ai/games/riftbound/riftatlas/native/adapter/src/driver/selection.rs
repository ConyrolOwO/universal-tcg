// Map recorded intent evidence to one native ballot submission.
use super::*;

pub(super) struct Choice {
    pub(super) input: SessionInput,
    pub(super) label: String,
    pub(super) input_label: String,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn choose_submission<R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    index: &CardIndex<'_>,
    request: SessionRequest,
    schema: Option<ChoiceSchema>,
    candidates: &[tcg_core::observation::CandidateAction],
    kernel: &Snapshot,
    target: &Snapshot,
    next_action: &str,
    window: &[TargetState],
    mapping: Option<usize>,
    intent: Option<&MacroIntent>,
    replay_window: &[serde_json::Value],
) -> Option<Choice> {
    let actor = request.actor.index();
    let views = describe_candidates(session, index, candidates, actor);
    let window_actions: Vec<String> = replay_window
        .iter()
        .filter_map(|value| {
            value
                .get("actionType")
                .and_then(|action| action.as_str())
                .map(str::to_owned)
        })
        .collect();
    let target = target.normalized();
    let kernel = kernel.normalized();
    let future_snapshots: Vec<Snapshot> = window
        .iter()
        .map(|target| target.snapshot.normalized())
        .collect();
    let hand_losses = hand_loss_sequence(&kernel, &future_snapshots);
    let play_kinds = [PRIORITY_PLAY_UNIT, PRIORITY_PLAY_GEAR, PRIORITY_PLAY_SPELL];
    let future_gains = future_board_gains(&kernel, &future_snapshots);
    let actor_seat = usize::from(actor);
    let play_intent = intent.filter(|intent| {
        matches!(
            intent.kind.as_str(),
            "play_unit" | "play_gear" | "play_spell" | "play_card"
        ) && intent.actor == Some(actor)
    });
    let named_play = play_intent.and_then(|intent| {
        let name = intent.details.get("card")?.as_str()?;
        let code = intent
            .details
            .get("cardCode")
            .and_then(serde_json::Value::as_str);
        index
            .resolve_named(name, code)
            .ok()
            .map(|card| index.card_slug(card))
    });
    let candidate_announces = |view: &CandidateView| -> bool {
        let Some(subject) = view.subject.as_deref() else {
            return false;
        };
        if play_intent.is_none() {
            return false;
        }
        if let Some(card) = named_play {
            return subject == card;
        }
        if hand_losses.iter().any(|lost| lost == subject) {
            return true;
        }
        view.subject_zone.is_some_and(|zone| {
            let occupied = zone_unit_names(&kernel, actor_seat, zone);
            occupied.iter().any(|card| card == subject)
                && future_gains.iter().any(|gain| gain == subject)
        })
    };
    let play_matches_hand_loss = views
        .iter()
        .any(|view| play_kinds.contains(&view.kind_code) && candidate_announces(view));

    // Cheapest observable deltas between the current kernel and the next target.
    let mut lost_hand: Vec<String> = Vec::new();
    let mut gained_hand: Vec<String> = Vec::new();
    let mut gained_base: Vec<String> = Vec::new();
    let mut gained_field: Vec<String> = Vec::new();
    let mut moved_units: Vec<String> = Vec::new();
    let mut expected_turn_advance = false;
    for seat in 0..2 {
        let left = &kernel.seats[seat];
        let right = &target.seats[seat];
        lost_hand.extend(multiset_delta(&left.hand, &right.hand).0);
        gained_hand.extend(multiset_delta(&left.hand, &right.hand).1);
        gained_base.extend(multiset_delta(&left.base, &right.base).1);
        gained_field.extend(multiset_delta(&left.battlefield_a, &right.battlefield_a).1);
        gained_field.extend(multiset_delta(&left.battlefield_b, &right.battlefield_b).1);
        moved_units.extend(multiset_delta(&left.base, &right.base).0);
        moved_units.extend(multiset_delta(&left.battlefield_a, &right.battlefield_a).0);
        moved_units.extend(multiset_delta(&left.battlefield_b, &right.battlefield_b).0);
    }
    if kernel.turn != target.turn || kernel.active_seat != target.active_seat {
        expected_turn_advance = true;
    }

    let candidates_by_kind = |kind: u16| -> Vec<usize> {
        views
            .iter()
            .filter(|view| view.kind_code == kind)
            .map(|view| view.index)
            .collect()
    };
    let option = |position: usize, label: String| -> Option<Choice> {
        let input = single_selection(schema?, candidates.len(), position)?;
        let input_label = format!("{input:?}");
        Some(Choice {
            input,
            label,
            input_label,
        })
    };

    // 0a) authoritative Move phase: pick the units the replay moves.
    let move_phase = matches!(request.phase, SessionPhase::Move)
        || (!views.is_empty() && views.iter().all(|view| view.kind_code == MOVE_UNIT_ACTION));
    if move_phase && !views.is_empty() {
        let mut moved: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
        for seat in 0..2 {
            for (kernel_zone, target_zone) in [
                (&kernel.seats[seat].base, &target.seats[seat].base),
                (
                    &kernel.seats[seat].battlefield_a,
                    &target.seats[seat].battlefield_a,
                ),
                (
                    &kernel.seats[seat].battlefield_b,
                    &target.seats[seat].battlefield_b,
                ),
            ] {
                let kernel_cards: std::collections::BTreeSet<&str> =
                    kernel_zone.iter().map(|unit| unit.card.as_str()).collect();
                let target_cards: std::collections::BTreeSet<&str> =
                    target_zone.iter().map(|unit| unit.card.as_str()).collect();
                for card in kernel_cards.difference(&target_cards) {
                    moved.insert(card);
                }
                for card in target_cards.difference(&kernel_cards) {
                    moved.insert(card);
                }
            }
        }
        let mut selection: Vec<u16> = Vec::new();
        for view in &views {
            if let Some(subject) = view.subject.as_deref()
                && (moved.is_empty() || moved.contains(subject))
                && let Ok(index) = u16::try_from(view.index)
            {
                selection.push(index);
            }
        }
        if !selection.is_empty() {
            selection.sort_unstable();
            return Some(Choice {
                input: SessionInput::Set(selection.clone()),
                label: "move_units".into(),
                input_label: format!("Set({selection:?})"),
            });
        }
    }

    // Discard targets are identified by the hand loss and matching trash
    // increment. A copy remaining in hand does not erase the recorded loss.
    let is_discard = |kind: u16| matches!(kind, 0x286 | 0x2d2 | 0x22a);
    if views.iter().any(|view| is_discard(view.kind_code)) {
        let revealed = views.iter().any(|view| view.kind_code == 0x22a);
        let affected = if revealed { 1 - actor_seat } else { actor_seat };
        let before = &kernel.seats[affected];
        let lost_and_moved = |end: &Snapshot, card: &str| {
            let after = &end.seats[affected];
            let copies =
                |zone: &[snapshot::UnitSnap]| zone.iter().filter(|unit| unit.card == card).count();
            let occurrences =
                |zone: &[String]| zone.iter().filter(|item| item.as_str() == card).count();
            copies(&before.hand) > copies(&after.hand)
                && (occurrences(&after.trash) > occurrences(&before.trash)
                    || revealed && after.deck.last().is_some_and(|bottom| bottom == card))
        };
        let matches = views.iter().filter(|view| {
            is_discard(view.kind_code)
                && view.subject.as_deref().is_some_and(|card| {
                    future_snapshots
                        .iter()
                        .any(|after| lost_and_moved(after, card))
                })
        });
        if let Some(view) = canonical_copy(session, request.actor, candidates, &kernel, matches) {
            return option(view.index, "recorded_hand_selection".into());
        }
    }

    // 0a3) legend-resource action: the replay plays a champion from the champion
    // zone through the Legend's resource ability (e.g. Scorn of the Moon).
    if play_intent.is_some()
        && !play_matches_hand_loss
        && next_action == "payment_batch"
        && views.iter().any(|view| view.kind_code == 0x260)
    {
        let champion_leaves = kernel
            .seats
            .iter()
            .zip(target.seats.iter())
            .any(|(left, right)| left.champion.is_some() && right.champion.is_none());
        let champion_enters_board =
            kernel
                .seats
                .iter()
                .zip(target.seats.iter())
                .any(|(left, right)| {
                    left.champion.as_deref().is_some_and(|champion| {
                        right.base.iter().any(|unit| unit.card == champion)
                            || right.battlefield_a.iter().any(|unit| unit.card == champion)
                            || right.battlefield_b.iter().any(|unit| unit.card == champion)
                    })
                });
        if (champion_leaves || champion_enters_board)
            && let Some(view) = views.iter().find(|view| view.kind_code == 0x260)
        {
            return option(view.index, "legend_resource_champion_play".into());
        }
    }

    // A newly drawn arrow in this operation is stronger evidence than a later
    // marker change. Leave same-name ambiguity for a subsequent exact anchor.
    let target_candidate =
        |view: &CandidateView| matches!(view.kind_code, SPELL_TARGET_ACTION | 0x272);
    if views.iter().any(target_candidate) {
        // Awaken and other turn-boundary changes do not identify a prior target.
        if kernel.turn != target.turn || kernel.active_seat != target.active_seat {
            return None;
        }
        let arrows: std::collections::BTreeSet<&str> = window
            .iter()
            .take_while(|frame| frame.snapshot.turn == kernel.turn)
            .flat_map(|frame| frame.targets_declared.iter())
            .filter(|(seat, _)| *seat == actor)
            .map(|(_, card)| card.as_str())
            .collect();
        if !arrows.is_empty() {
            let matches = views.iter().filter(|view| {
                target_candidate(view)
                    && view
                        .subject
                        .as_deref()
                        .is_some_and(|card| arrows.contains(card))
            });
            if arrows.len() == 1
                && let Some(view) =
                    canonical_copy(session, request.actor, candidates, &kernel, matches)
            {
                return option(view.index, "declare_arrow_target".into());
            }
            return None;
        }
        let mut changed_units: Vec<String> = Vec::new();
        for seat in 0..2 {
            for (left, right) in [
                (&kernel.seats[seat].base, &target.seats[seat].base),
                (
                    &kernel.seats[seat].battlefield_a,
                    &target.seats[seat].battlefield_a,
                ),
                (
                    &kernel.seats[seat].battlefield_b,
                    &target.seats[seat].battlefield_b,
                ),
                (&kernel.seats[seat].hand, &target.seats[seat].hand),
            ] {
                for unit in right {
                    let before = left.iter().find(|before| before.card == unit.card);
                    if before != Some(unit) && !changed_units.contains(&unit.card) {
                        changed_units.push(unit.card.clone());
                    }
                }
                for unit in left {
                    if !right.iter().any(|after| after.card == unit.card)
                        && !changed_units.contains(&unit.card)
                    {
                        changed_units.push(unit.card.clone());
                    }
                }
            }
        }
        let mut matches = views.iter().filter(|view| {
            target_candidate(view)
                && view
                    .subject
                    .as_deref()
                    .is_some_and(|subject| changed_units.iter().any(|card| card == subject))
        });
        if let Some(view) = matches.next()
            && matches.next().is_none()
        {
            return option(view.index, "declare_target_from_state_delta".into());
        }
        return None;
    }

    if matches!(
        request.phase,
        SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::DeckInspection { .. })
    ) {
        let added = multiset_delta(
            &kernel.seats[actor_seat].hand,
            &target.seats[actor_seat].hand,
        )
        .1;
        if let Some(view) = views.iter().find(|view| {
            view.kind_code == 0x224
                && view
                    .subject
                    .as_ref()
                    .is_some_and(|card| added.contains(card))
        }) {
            return option(view.index, "take_inspected_card".into());
        }
        if next_action == "clear_deck_peek"
            && added.is_empty()
            && matches!(schema, Some(ChoiceSchema::Set { min: 0, .. }))
        {
            return Some(Choice {
                input: SessionInput::Set(Vec::new()),
                label: "decline_inspected_card".into(),
                input_label: "Set([])".into(),
            });
        }
        return None;
    }

    // 0b) deck-inspection (predict / look-then-take): keep the revealed card
    // when the replay moves a card out of the deck into hand or trash.
    if views
        .iter()
        .any(|view| matches!(view.kind_code, PREDICT_KEEP | PREDICT_RECYCLE))
    {
        let deck_shrinks = kernel
            .seats
            .iter()
            .zip(target.seats.iter())
            .any(|(left, right)| right.deck.len() < left.deck.len());
        let card_gained = kernel
            .seats
            .iter()
            .zip(target.seats.iter())
            .any(|(left, right)| {
                right.hand.len() > left.hand.len()
                    || right.trash.len() > left.trash.len()
                    || right.base.len() > left.base.len()
                    || right.battlefield_a.len() > left.battlefield_a.len()
                    || right.battlefield_b.len() > left.battlefield_b.len()
            });
        let before = &kernel.seats[actor_seat].deck;
        let after = &target.seats[actor_seat].deck;
        let rotated = before.len() > 1
            && before.len() == after.len()
            && before[1..] == after[..after.len() - 1]
            && before.first() == after.last();
        if !rotated && !(deck_shrinks && card_gained) && next_action != "clear_deck_peek" {
            return None;
        }
        let choose_keep = !rotated;
        let wanted = if choose_keep {
            PREDICT_KEEP
        } else {
            PREDICT_RECYCLE
        };
        if let Some(view) = views.iter().find(|view| view.kind_code == wanted) {
            return option(
                view.index,
                if choose_keep {
                    "predict_keep".into()
                } else {
                    "predict_recycle".into()
                },
            );
        }
    }

    // 1) resource payment: RiftAtlas batches payments into one `payment_batch`
    // frame, but the kernel offers one rune action per priority decision. Walk
    // the recorded final rune state one action at a time (recycle first for
    // runes that leave the area, then exhaust the rest).
    let payment_frame_next = matches!(
        next_action,
        "payment_batch" | "rune_batch" | "toggle_exhausted" | "adjust_floating_resource"
    );
    let rune_candidates: Vec<&CandidateView> = views
        .iter()
        .filter(|view| matches!(view.kind_code, RUNE_EXHAUST | RUNE_RECYCLE))
        .collect();
    if !rune_candidates.is_empty()
        && kernel.turn == target.turn
        && kernel.active_seat == target.active_seat
    {
        let actor_seat = usize::from(actor);
        // RiftAtlas logs `payment_batch` as one frame but the kernel plays each
        // rune action as a separate priority decision. Replay semantics observed
        // in the corpus: exhaust first (including the rune that is later
        // recycled, which is why a 5E/1P payment exhausts five and recycles one),
        // then recycle the surplus rune. Walk that sequence one action at a time.
        let kernel_runes = &kernel.seats[actor_seat].runes;
        let target_runes = &target.seats[actor_seat].runes;
        let kernel_exhausted = kernel_runes.iter().filter(|rune| rune.exhausted).count();
        let target_exhausted = target_runes.iter().filter(|rune| rune.exhausted).count();
        let mut kernel_counts: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        for rune in kernel_runes {
            *kernel_counts.entry(rune.card.as_str()).or_default() += 1;
        }
        let mut target_counts: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        for rune in target_runes {
            *target_counts.entry(rune.card.as_str()).or_default() += 1;
        }
        let removed: Vec<&str> = kernel_counts
            .iter()
            .filter_map(|(card, kernel_count)| {
                let target_count = target_counts.get(card).copied().unwrap_or(0);
                (target_count < *kernel_count).then_some(*card)
            })
            .collect();
        let removed_total: usize = removed
            .iter()
            .map(|card| kernel_counts.get(card).copied().unwrap_or(0))
            .sum::<usize>()
            .saturating_sub(
                removed
                    .iter()
                    .map(|card| target_counts.get(card).copied().unwrap_or(0))
                    .sum::<usize>(),
            );
        let exhaust_budget = target_exhausted + removed_total;
        let need_exhaust = exhaust_budget.saturating_sub(kernel_exhausted);
        let need_recycle = removed_total.saturating_sub(
            kernel_runes
                .iter()
                .filter(|rune| !rune.exhausted)
                .count()
                .min(removed_total),
        );
        let payment_needed =
            need_exhaust > 0 || target_rune_count_lt(kernel_runes.len(), target_runes.len());
        if std::env::var("RIFTATLAS_DEBUG_PAY").is_ok() {
            eprintln!(
                "    PAY needExhaust={need_exhaust} kernelExh={kernel_exhausted} targetExh={target_exhausted} removed={removed:?} removedTotal={removed_total} next={next_action} playMatch={play_matches_hand_loss}"
            );
        }
        if payment_needed && payment_frame_next {
            if need_exhaust > 0 {
                let exhausted_for = |runes: &[snapshot::UnitSnap], card: &str| {
                    runes
                        .iter()
                        .filter(|rune| rune.exhausted && rune.card == card)
                        .count()
                };
                let matching_type = |view: &&&CandidateView| {
                    view.kind_code == RUNE_EXHAUST
                        && view.subject.as_deref().is_some_and(|card| {
                            exhausted_for(kernel_runes, card) < exhausted_for(target_runes, card)
                        })
                };
                let removed_type = |view: &&&CandidateView| {
                    view.kind_code == RUNE_EXHAUST
                        && view
                            .subject
                            .as_deref()
                            .is_some_and(|card| removed.contains(&card))
                };
                if let Some(candidate) = rune_candidates
                    .iter()
                    .find(matching_type)
                    .or_else(|| rune_candidates.iter().find(removed_type))
                {
                    return option(
                        candidate.index,
                        format!("tap_rune {}", candidate.subject.as_deref().unwrap_or("?")),
                    );
                }
            }
            for removed_card in &removed {
                if let Some(candidate) = rune_candidates.iter().find(|view| {
                    view.kind_code == RUNE_RECYCLE && view.subject.as_deref() == Some(*removed_card)
                }) {
                    return option(candidate.index, format!("recycle_rune {removed_card}"));
                }
            }
            if target_runes.len() < kernel_runes.len()
                && let Some(candidate) = rune_candidates
                    .iter()
                    .find(|view| view.kind_code == RUNE_RECYCLE)
            {
                return option(candidate.index, "recycle_rune".into());
            }
            let _ = need_recycle;
        }
    }

    let continuation = match request.phase {
        SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::SpellResources { .. }) => {
            Some(0x223)
        }
        SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::DeploymentResources {
            ..
        }) => Some(0x261),
        _ => None,
    };
    if let Some(continuation) = continuation {
        let named_source = replay_window.iter().any(|entry| {
            entry
                .get("text")
                .and_then(serde_json::Value::as_str)
                .and_then(|line| {
                    line.rsplit_once(" · ")
                        .map(|(_, source)| source.trim_end_matches('.'))
                })
                .and_then(|source| index.resolve_named(source, None).ok())
                .is_some_and(|definition| {
                    views.iter().any(|view| {
                        view.kind_code == 0x260
                            && view.subject.as_deref() == Some(index.card_slug(definition))
                    })
                })
        });
        if named_source {
            let mut legend = views.iter().filter(|view| view.kind_code == 0x260);
            if let Some(view) = legend.next()
                && legend.next().is_none()
            {
                return option(view.index, "recorded_legend_payment".into());
            }
            return None;
        }
        if let Some(view) = views.iter().find(|view| view.kind_code == continuation) {
            return option(view.index, "continue_resource_payment".into());
        }
    }

    // 2) playing a card from hand or another playable zone. RiftAtlas may log
    // the payment before the card physically leaves its zone, so scan the
    // lookahead window for the first target where the card is announced.
    let announces = views
        .iter()
        .filter(|view| play_kinds.contains(&view.kind_code) && candidate_announces(view));
    let zones = session.duel().zones();
    let a = mapping.unwrap_or(0);
    let play_zone = |card: &str| {
        let count =
            |units: &[snapshot::UnitSnap]| units.iter().filter(|unit| unit.card == card).count();
        let before = &kernel.seats[actor_seat];
        future_snapshots.iter().find_map(|snapshot| {
            let after = &snapshot.seats[actor_seat];
            let mut gains = [
                (
                    zones.owned(request.actor, SeatZone::Base),
                    &before.base,
                    &after.base,
                ),
                (
                    Some(zones.fields[a]),
                    &before.battlefield_a,
                    &after.battlefield_a,
                ),
                (
                    Some(zones.fields[1 - a]),
                    &before.battlefield_b,
                    &after.battlefield_b,
                ),
            ]
            .into_iter()
            .filter(|(_, before, after)| count(after) > count(before));
            let (zone, from, entered) = gains.next()?;
            if gains.next().is_some() {
                return None;
            }
            let exhausted = |units: &[snapshot::UnitSnap]| {
                units
                    .iter()
                    .filter(|unit| unit.card == card && unit.exhausted)
                    .count()
            };
            Some((zone?, exhausted(entered) > exhausted(from)))
        })
    };
    let matching =
        announces.filter(|view| {
            view.kind_code != PRIORITY_PLAY_UNIT
                || view.subject.as_deref().and_then(play_zone).is_none_or(
                    |(zone, enters_exhausted)| {
                        view.aux == u16::from(zone.0)
                            && (!enters_exhausted
                                || view.flags & tcg_riftbound::ballots::ACCELERATE == 0)
                    },
                )
        });
    if let Some(view) = canonical_copy(session, request.actor, candidates, &kernel, matching) {
        return option(
            view.index,
            format!(
                "{} {}",
                kind_name(view.kind_code),
                view.subject.as_deref().unwrap_or("?")
            ),
        );
    }
    let _ = (&lost_hand, &gained_base, &gained_field);

    // 2b) beginning step: the replay's `end_beginning_phase` is a priority pass
    // for both seats before the kernel channels/draws into the main phase.
    if kernel.phase.eq_ignore_ascii_case("beginning")
        && (target.phase.eq_ignore_ascii_case("main")
            || window_actions
                .iter()
                .any(|action| action == "end_beginning_phase"))
        && let Some(position) = candidates_by_kind(PRIORITY_PASS).into_iter().next()
    {
        return option(position, "end_beginning_phase(pass)".into());
    }

    // 3) explicit end of turn.
    if expected_turn_advance
        && kernel.phase.eq_ignore_ascii_case("main")
        && let Some(position) = candidates_by_kind(PRIORITY_END_TURN).into_iter().next()
    {
        return option(position, "end_turn".into());
    }

    // 4) movement: a unit appears in a different zone.
    if intent
        .is_some_and(|intent| matches!(intent.kind.as_str(), "move_units" | "battlefield_conquer"))
        && !moved_units.is_empty()
    {
        let zones = session.duel().zones();
        let a = mapping.unwrap_or(0);
        let left = &kernel.seats[actor_seat];
        let right = &target.seats[actor_seat];
        let destinations = [
            (
                zones.owned(request.actor, SeatZone::Base),
                &left.base,
                &right.base,
            ),
            (
                Some(zones.fields[a]),
                &left.battlefield_a,
                &right.battlefield_a,
            ),
            (
                Some(zones.fields[1 - a]),
                &left.battlefield_b,
                &right.battlefield_b,
            ),
        ];
        for (zone, before, after) in destinations {
            if let Some(zone) = zone
                && multiset_delta(before, after)
                    .1
                    .iter()
                    .any(|card| moved_units.contains(card))
                && let Some(view) = views
                    .iter()
                    .find(|view| view.kind_code == PRIORITY_MOVE && view.aux == u16::from(zone.0))
            {
                return option(view.index, "move".into());
            }
        }
    }

    let exhausted_legend = replay_window.iter().rev().find_map(|entry| {
        if entry.get("actionType")?.as_str()? != "toggle_exhausted" {
            return None;
        }
        let (_, name) = entry.get("text")?.as_str()?.split_once(" exhausted ")?;
        index
            .resolve_named(name.trim_end_matches('.'), None)
            .ok()
            .map(|card| index.card_slug(card))
    });
    if let Some(legend) = exhausted_legend
        && kernel.seats[actor_seat].legend.as_deref() == Some(legend)
    {
        let mut sources = views
            .iter()
            .filter(|view| view.kind_code == 0x260 && view.subject.as_deref() == Some(legend));
        if let Some(view) = sources.next()
            && sources.next().is_none()
        {
            return option(view.index, "recorded_legend_exhaust".into());
        }
    }

    // A resolved spell or deployment and a subsequent manual Equip can be
    // recorded in one tabletop group. Require a newly attached gear in the
    // actor's actual destination state, even if the group is called play_gear.
    let attachments_changed = |host: &snapshot::UnitSnap, gear: &str| {
        host.attachments.iter().any(|card| card == gear)
            && !board_units(&kernel, actor_seat).any(|before| {
                before.card == host.card && before.attachments.iter().any(|card| card == gear)
            })
    };
    let observed_gear = |gear: &str| {
        future_snapshots
            .iter()
            .any(|end| board_units(end, actor_seat).any(|host| attachments_changed(host, gear)))
    };
    let activate = views.iter().filter(|view| {
        view.kind_code == PRIORITY_ACTIVATE_GEAR
            && view.subject.as_deref().is_some_and(observed_gear)
    });
    if let Some(view) = canonical_copy(session, request.actor, candidates, &kernel, activate) {
        return option(view.index, "recorded_equip_activation".into());
    }

    if matches!(
        request.phase,
        SessionPhase::Priority(tcg_riftbound::duel::PriorityPrompt::EquipmentHost { .. })
    ) {
        let hosts = views.iter().filter(|view| {
            view.kind_code == 0x287
                && view.subject.as_deref().is_some_and(|card| {
                    future_snapshots.iter().any(|end| {
                        board_units(end, actor_seat).any(|host| {
                            host.card == card
                                && host
                                    .attachments
                                    .iter()
                                    .any(|gear| attachments_changed(host, gear))
                        })
                    })
                })
        });
        if let Some(view) = canonical_copy(session, request.actor, candidates, &kernel, hosts) {
            return option(view.index, "recorded_equipment_host".into());
        }
    }

    if let Some(intent) = intent.filter(|op| op.kind == "hide_card" && op.actor == Some(actor))
        && let Some(card) = operation_card(index, intent)
    {
        let field = match intent.details.get("to").and_then(serde_json::Value::as_str) {
            Some("battlefieldA") => Some(zones.fields[a]),
            Some("battlefieldB") => Some(zones.fields[1 - a]),
            _ => None,
        };
        let choices = views.iter().filter(|view| {
            view.kind_code == PRIORITY_HIDE
                && view.subject.as_deref() == Some(card)
                && field.is_none_or(|field| view.aux == u16::from(field.0))
        });
        if let Some(view) = canonical_copy(session, request.actor, candidates, &kernel, choices) {
            return option(view.index, format!("hide {card}"));
        }
    }

    // 7) fall back to passing priority when the window is bookkeeping only.
    if let Some(position) = candidates_by_kind(PRIORITY_PASS).into_iter().next() {
        return option(position, "pass".into());
    }

    // 8) forced single candidate.
    if views.len() == 1
        && matches!(
            schema,
            Some(
                ChoiceSchema::Option
                    | ChoiceSchema::Set { min: 1, .. }
                    | ChoiceSchema::Ordered { min: 1, .. }
            )
        )
    {
        let position = views[0].index;
        let view = &views[position];
        let label = format!("forced {}", view.kind);
        return option(position, label);
    }
    None
}

fn board_units(snapshot: &Snapshot, seat: usize) -> impl Iterator<Item = &snapshot::UnitSnap> {
    let seat = &snapshot.seats[seat];
    seat.base
        .iter()
        .chain(&seat.battlefield_a)
        .chain(&seat.battlefield_b)
        .chain(&seat.battlefield_c)
}

fn operation_card<'a>(index: &'a CardIndex<'_>, intent: &MacroIntent) -> Option<&'a str> {
    let name = intent
        .details
        .get("card")
        .or_else(|| intent.details.get("gear"))?
        .as_str()?;
    let code = intent
        .details
        .get("cardCode")
        .and_then(serde_json::Value::as_str);
    index
        .resolve_named(name, code)
        .ok()
        .map(|card| index.card_slug(card))
}

/// Canonicalize identical native offers only when their subjects agree in live
/// state and the recorded projection has no distinct copy markers.
fn canonical_copy<'a, R: RngSource + Clone>(
    session: &RiftboundSession<'_, R>,
    chooser: SeatId,
    candidates: &[tcg_core::observation::CandidateAction],
    snapshot: &Snapshot,
    mut eligible: impl Iterator<Item = &'a CandidateView>,
) -> Option<&'a CandidateView> {
    let first = eligible.next()?;
    let Some(second) = eligible.next() else {
        return Some(first);
    };
    let first_action = candidates.get(first.index)?;
    let duel = session.duel();
    let world = duel.world();
    let source = |action: &tcg_core::observation::CandidateAction| {
        let entity = duel.visible_choice_entity(chooser, action.subject?)?.entity;
        Some((world.locate(entity)?.zone, *world.entity(entity)?))
    };
    let (zone, state) = source(first_action)?;
    let zones = duel.zones();
    let field_zones = &zones.fields;
    let subject = first.subject.as_deref()?;
    let equivalent = |other: &CandidateView| {
        let Some(action) = candidates.get(other.index) else {
            return false;
        };
        action.kind == first_action.kind
            && action.target == first_action.target
            && action.aux == first_action.aux
            && action.flags == first_action.flags
            && source(action) == Some((zone, state))
    };
    if !equivalent(second) || !eligible.all(equivalent) {
        return None;
    }
    if zones.owned(state.controller, SeatZone::Hand) == Some(zone) {
        return Some(first);
    }
    let owner = &snapshot.seats[usize::from(state.controller.index())];
    let units = if zones.owned(state.controller, SeatZone::Base) == Some(zone) {
        &owner.base
    } else if field_zones.contains(&zone) {
        // Replay field A/B can be permuted. Only equivalence for all copies on
        // both fields is sufficient without binding object IDs to a field.
        let unit = owner
            .battlefield_a
            .iter()
            .chain(&owner.battlefield_b)
            .find(|unit| unit.card == subject)?;
        let same = owner
            .battlefield_a
            .iter()
            .chain(&owner.battlefield_b)
            .filter(|copy| copy.card == subject)
            .all(|copy| {
                copy == unit && copy.might == unit.might && copy.attachments == unit.attachments
            });
        return same.then_some(first);
    } else {
        return None;
    };
    let mut copies = units.iter().filter(|unit| unit.card == subject);
    let unit = copies.next()?;
    copies
        .all(|copy| {
            copy == unit && copy.might == unit.might && copy.attachments == unit.attachments
        })
        .then_some(first)
}

pub(super) fn single_selection(
    schema: ChoiceSchema,
    candidate_count: usize,
    position: usize,
) -> Option<SessionInput> {
    if position >= candidate_count {
        return None;
    }
    let position = u16::try_from(position).ok()?;
    if !schema.accepts_selection(&[position], &[position]) {
        return None;
    }
    match schema {
        ChoiceSchema::Option => Some(SessionInput::Option(position)),
        ChoiceSchema::Set { .. } | ChoiceSchema::Ordered { .. } => {
            Some(SessionInput::Set(vec![position]))
        }
        ChoiceSchema::Allocate { .. } => None,
    }
}

fn multiset_delta(
    left: &[snapshot::UnitSnap],
    right: &[snapshot::UnitSnap],
) -> (Vec<String>, Vec<String>) {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<&snapshot::UnitSnap, isize> = BTreeMap::new();
    for unit in left {
        *counts.entry(unit).or_default() += 1;
    }
    for unit in right {
        *counts.entry(unit).or_default() -= 1;
    }
    let mut lost = Vec::new();
    let mut gained = Vec::new();
    for (unit, count) in counts {
        if count < 0 {
            for _ in 0..(-count) {
                gained.push(unit.card.clone());
            }
        } else if count > 0 {
            for _ in 0..count {
                lost.push(unit.card.clone());
            }
        }
    }
    (lost, gained)
}

fn hand_loss_sequence(kernel: &Snapshot, future: &[Snapshot]) -> Vec<String> {
    let mut losses = Vec::new();
    for seat in 0..2 {
        let baseline = &kernel.seats[seat].hand;
        let mut previous = baseline.clone();
        for snapshot in future {
            let current = &snapshot.seats[seat].hand;
            let mut counts: std::collections::BTreeMap<&str, isize> =
                std::collections::BTreeMap::new();
            for unit in &previous {
                *counts.entry(unit.card.as_str()).or_default() += 1;
            }
            for unit in current {
                *counts.entry(unit.card.as_str()).or_default() -= 1;
            }
            for (card, count) in counts {
                if count > 0 {
                    for _ in 0..count {
                        losses.push(card.to_owned());
                    }
                }
            }
            previous = current.clone();
        }
    }
    losses
}

/// Card names that appear on a board zone of a future snapshot but not in the
/// kernel snapshot (covers plays from hand, champion or legend zones).
fn future_board_gains(kernel: &Snapshot, future: &[Snapshot]) -> Vec<String> {
    let mut gains = Vec::new();
    for seat in 0..2 {
        let baseline: std::collections::BTreeSet<&str> = kernel.seats[seat]
            .base
            .iter()
            .chain(kernel.seats[seat].battlefield_a.iter())
            .chain(kernel.seats[seat].battlefield_b.iter())
            .map(|unit| unit.card.as_str())
            .collect();
        for snapshot in future {
            for unit in snapshot.seats[seat]
                .base
                .iter()
                .chain(snapshot.seats[seat].battlefield_a.iter())
                .chain(snapshot.seats[seat].battlefield_b.iter())
            {
                if !baseline.contains(unit.card.as_str())
                    && !gains.iter().any(|gain: &String| gain == &unit.card)
                {
                    gains.push(unit.card.clone());
                }
            }
        }
    }
    gains
}

/// Occupied unit names of the kernel zone that a candidate subject lives in.
fn zone_unit_names(snapshot: &Snapshot, seat: usize, zone: u8) -> Vec<String> {
    // Seat 0 zones: hand 5, base 7, legend 11, champion 12.
    // Seat 1 zones: hand 17, base 19, legend 23, champion 24.
    match (seat, zone) {
        (0, 5) | (1, 17) => snapshot.seats[seat]
            .hand
            .iter()
            .map(|unit| unit.card.clone())
            .collect(),
        (0, 11) | (1, 23) => snapshot.seats[seat].legend.iter().cloned().collect(),
        (0, 12) | (1, 24) => snapshot.seats[seat].champion.iter().cloned().collect(),
        (0, 7) | (1, 19) => snapshot.seats[seat]
            .base
            .iter()
            .map(|unit| unit.card.clone())
            .collect(),
        _ => Vec::new(),
    }
}

fn target_rune_count_lt(kernel: usize, target: usize) -> bool {
    target < kernel
}

#[cfg(test)]
mod submission_tests {
    use super::*;

    #[test]
    fn singleton_obeys_the_live_ballot_shape() {
        assert_eq!(
            single_selection(ChoiceSchema::Option, 3, 1),
            Some(SessionInput::Option(1))
        );
        assert_eq!(
            single_selection(ChoiceSchema::Set { min: 1, max: 1 }, 3, 1),
            Some(SessionInput::Set(vec![1]))
        );
        assert_eq!(
            single_selection(ChoiceSchema::Ordered { min: 0, max: 1 }, 3, 1),
            Some(SessionInput::Set(vec![1]))
        );
        assert_eq!(
            single_selection(ChoiceSchema::Set { min: 2, max: 3 }, 3, 1),
            None
        );
        assert_eq!(single_selection(ChoiceSchema::Option, 3, 3), None);
    }
}

//! Compact, lossless ragged batches. Flat token rows are shared across pages.
//! Frame-local coordinates are never entity IDs. In token side tables `token`
//! indexes a flat row, while destinations and ordered links are frame-local.
//! An optional nonnegative scalar uses -1 for None. The signed keywords column
//! preserves all 64 bits. Use column.view(np.uint64) before NumPy bit shifts.

use super::*;
use std::collections::BTreeMap;

pub enum NumericBuffer {
    I64(Vec<i64>),
    U64(Vec<u64>),
    U16(Vec<u16>),
    F32(Vec<f32>),
}

pub type NamedBuffer = (&'static str, &'static [&'static str], NumericBuffer);

/// Column names define the wire order and also give each Rust row its static width.
macro_rules! buffers {
    ($($name:ident: $ty:ty => $variant:ident [$($col:ident),+]),+ $(,)?) => {
        #[derive(Debug, PartialEq)]
        pub struct PackedWorldBatch {
            pub abi: &'static str,
            pub own_pool: Option<Vec<[i64; 3]>>,
            pub syn_bitmask_u16: Option<Vec<u16>>,
            pub syn_entity_scalars: Option<Vec<[f32; 5]>>,
            $(pub $name: Vec<[$ty; {[$(stringify!($col)),+].len()}]>,)+
            pub rel_bitmask_u16:Vec<u16>,
        }
        impl Default for PackedWorldBatch {
            fn default() -> Self { Self {
                abi: FEAT_ABI_VERSION,
                own_pool: None,
                syn_bitmask_u16: None,
                syn_entity_scalars: None,
                $($name:Vec::new(),)+
                rel_bitmask_u16:Vec::new(),
            } }
        }
        impl PackedWorldBatch {
            pub const COLUMNS:&'static [(&'static str,&'static [&'static str])] = &[
                $((stringify!($name),&[$(stringify!($col)),+]),)+
                ("rel_bitmask_u16",&["bits"]),
            ];
            /// Transfer ownership without a per-row copy or boxed scalar conversion.
            pub fn into_buffers(self) -> Vec<NamedBuffer> {
                let mut buffers = vec![$((stringify!($name), &[$(stringify!($col)),+][..], NumericBuffer::$variant(self.$name.into_flattened())),)+
                    ("rel_bitmask_u16",&["bits"],NumericBuffer::U16(self.rel_bitmask_u16))];
                if let Some(rows) = self.own_pool {
                    buffers.push(("own_pool", &["frame","definition","count"],NumericBuffer::I64(rows.into_flattened())));
                }
                if let Some(bits) = self.syn_bitmask_u16 {
                    buffers.push(("syn_bitmask_u16", &["bits"], NumericBuffer::U16(bits)));
                }
                if let Some(rows) = self.syn_entity_scalars {
                    buffers.push((
                        "syn_entity_scalars",
                        &["partner_visible", "partner_deck_mass", "exposure", "combo_depth", "on_loop"],
                        NumericBuffer::F32(rows.into_flattened()),
                    ));
                }
                buffers
            }
        }
    }
}
buffers! {
    frames: u64 => U64 [viewer,request,opp_decklist_visibility,token_start,length,untrimmed_len,bucket,relation_start,page_start,page_count],
    bucket_counts: u64 => U64 [bucket,count],
    global: i64 => I64 [turn,starting_seat_is_own,is_my_turn,has_priority,phase_id,window_type,chain_len,steps_in_turn,
        showdown_site,attacker_is_own,focus_is_own,shape,min,max,budget,min_each,max_each,allow_unused,is_chain_window],
    global_player: i64 => I64 [is_own,score,win_target,distance_to_win,is_match_point,pending_hold_score,total_resources,
        available_resources,hand_count,hidden_hand_count,deck_left,graveyard_count,concealed_count,acted_this_turn,
        one_shot_discount,one_shot_power_discount,persistent_discount,persistent_power_discount,
        dialect0,dialect1,dialect2,dialect3,dialect4,dialect5,dialect6,dialect7,dialect8,dialect9,dialect10,dialect11,dialect12,dialect13,dialect14],
    token_header: i64 => I64 [kind,role,topology,local_position,definition],
    entity_dyn: i64 => I64 [curr_atk,curr_hp,remaining_hp,damage_taken,curr_cost,chain_pos_from_top,atk_delta,cost_delta,
        is_own,is_resource_card,is_exhausted,summoning_sick,can_act_now,is_face_down_hidden,is_on_chain,is_scoring_or_win_trigger,
        controller_is_own,has_scored_own,has_scored_opp,concealed_slots_own,concealed_slots_opp,hide_energy,hide_power,
        can_afford,alternate_cost,is_prompt_source,incoming_chain_target_count,zone_kind,chain_kind,is_reflexive,selected_mode,
        turns_on_board,acted_count,counters,keywords,option_kind,option_aux,option_flags,stack_count],
    history_event: i64 => I64 [token,is_draw,verb,actor_is_own,turns_ago,steps_ago,phase_id,is_chain_response,
        card,cost_paid,open_resources_after,hand_size_after,score_delta,units_destroyed],
    quotes: i64 => I64 [token,energy,power],
    activation_quotes: i64 => I64 [token,verb,energy,power],
    cost_modifiers: i64 => I64 [token,beneficiary_is_own,destination,route,resource,amount,floor,once_per_turn,consumed],
    already_selected_order: i64 => I64 [token,ordinal],
    produced_energy: i64 => I64 [token,amount],
    ordered_targets: i64 => I64 [frame,source_chain_idx,role_id,ordinal,target_idx],
    opp_pool: i64 => I64 [frame,definition,count],
    known_deck_positions: i64 => I64 [frame,is_own,slot,definition],
    revealed_faces: i64 => I64 [frame,is_own,definition],
    pages: u64 => U64 [frame,key_start,length,bucket],
    page_keys: u64 => U64 [viewer,request,index,owned],
}

fn maybe<T: Into<i64>>(v: Option<T>) -> i64 {
    v.map_or(-1, Into::into)
}

impl PackedWorldBatch {
    /// `frames` records both exact dense relation offsets and page gather maps.
    /// The two rows per frame in global_player are own, then opponent. Histories
    /// use card=-2 for hidden cards and -1 for actions without a card.
    pub fn pack(worlds: &[&UniversalWorldIr]) -> Result<Self, String> {
        let mut out = Self::default();
        let mut buckets = BTreeMap::<u64, u64>::new();
        for (index, &w) in worlds.iter().enumerate() {
            w.validate()?;
            let frame = index as i64;
            if w.own_pool.is_some() != worlds[0].own_pool.is_some() {
                return Err("mixed deck summary modes".into());
            }
            if w.syn_bitmask_u16.is_some() != worlds[0].syn_bitmask_u16.is_some()
                || w.syn_entity_scalars.is_some() != worlds[0].syn_entity_scalars.is_some()
            {
                return Err("mixed synergy modes".into());
            }
            if let Some(pool) = &w.own_pool {
                out.own_pool
                    .get_or_insert_with(Vec::new)
                    .extend(pool.iter().map(|(&d, &n)| [frame, d.into(), n.into()]));
            }
            if let Some(syn) = &w.syn_bitmask_u16 {
                out.syn_bitmask_u16
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(syn);
            }
            if let Some(scalars) = &w.syn_entity_scalars {
                out.syn_entity_scalars
                    .get_or_insert_with(Vec::new)
                    .extend_from_slice(scalars);
            }
            let bucket = w.bucket_or_exact() as u64;
            *buckets.entry(bucket).or_default() += 1;
            let pages = w.pages();
            out.frames.push([
                w.viewer as u64,
                w.request,
                w.decklist_visibility as u64,
                out.token_header.len() as u64,
                w.tokens.len() as u64,
                w.untrimmed_len as u64,
                bucket,
                out.rel_bitmask_u16.len() as u64,
                out.pages.len() as u64,
                pages.len() as u64,
            ]);
            for page in pages {
                let len = page.indices.len();
                let bucket = BUCKETS.into_iter().find(|&b| b >= len).unwrap_or(len);
                out.pages.push([
                    index as u64,
                    out.page_keys.len() as u64,
                    len as u64,
                    bucket as u64,
                ]);
                let mut owned = page.owned.into_iter().peekable();
                for local in page.indices {
                    let owns = owned.next_if_eq(&local).is_some();
                    out.page_keys
                        .push([w.viewer as u64, w.request, local as u64, u64::from(owns)]);
                }
                debug_assert!(owned.next().is_none());
            }
            out.rel_bitmask_u16.extend_from_slice(&w.relations.bits);
            let g = &w.global;
            out.global.push([
                g.turn.into(),
                maybe(g.starting_seat_is_own),
                g.is_my_turn.into(),
                g.has_priority.into(),
                g.phase_id.into(),
                g.window_type.into(),
                g.chain_len as i64,
                maybe(g.steps_in_turn),
                g.showdown_site.map_or(-1, |v| v as i64),
                maybe(g.attacker_is_own),
                maybe(g.focus_is_own),
                g.shape.into(),
                g.min.into(),
                g.max.into(),
                g.budget.into(),
                g.min_each.into(),
                g.max_each.into(),
                g.allow_unused.into(),
                g.is_chain_window.into(),
            ]);
            for p in &w.players {
                let mut row = [0; 33];
                row[..18].copy_from_slice(&[
                    p.is_own.into(),
                    p.score.into(),
                    p.win_target.into(),
                    p.distance_to_win.into(),
                    p.is_match_point.into(),
                    maybe(p.pending_hold_score),
                    p.total_resources.into(),
                    p.available_resources.into(),
                    p.hand_count.into(),
                    p.hidden_hand_count.into(),
                    p.deck_left.into(),
                    p.graveyard_count.into(),
                    p.concealed_count as i64,
                    maybe(p.acted_this_turn),
                    maybe(p.one_shot_discount),
                    maybe(p.one_shot_power_discount),
                    maybe(p.persistent_discount),
                    maybe(p.persistent_power_discount),
                ]);
                row[18..].copy_from_slice(&p.dialect.map(i64::from));
                out.global_player.push(row);
            }
            for t in &w.tokens {
                out.push_token(t)?;
            }
            out.ordered_targets
                .extend(w.ordered_targets.iter().map(|l| {
                    [
                        frame,
                        l.source_chain_idx as i64,
                        l.role_id.into(),
                        l.ordinal as i64,
                        l.target_idx as i64,
                    ]
                }));
            out.opp_pool.extend(
                w.opp_pool
                    .iter()
                    .map(|(&id, &count)| [frame, id.into(), count.into()]),
            );
            out.known_deck_positions.extend(
                w.known_deck_positions
                    .iter()
                    .map(|&(own, slot, def)| [frame, own.into(), slot.into(), def.into()]),
            );
            out.revealed_faces.extend(
                w.revealed_faces
                    .iter()
                    .map(|&(own, def)| [frame, own.into(), def.into()]),
            );
        }
        out.bucket_counts = buckets.into_iter().map(|(k, v)| [k, v]).collect();
        Ok(out)
    }
    fn push_token(&mut self, t: &WorldToken) -> Result<(), String> {
        let i = self.token_header.len() as i64;
        let h = &t.header;
        self.token_header.push([
            h.kind as i64,
            h.role as i64,
            h.topology as i64,
            h.local_position as i64,
            maybe(h.definition),
        ]);
        let e = &t.entity;
        let [kind, aux, flags] = e.option_parameters.map_or([-1; 3], |p| p.map(i64::from));
        let (energy, power) = e
            .hide_quote
            .map_or((-1, -1), |(a, b)| (i64::from(a), i64::from(b)));
        self.entity_dyn.push([
            e.curr_atk.into(),
            e.curr_hp.into(),
            e.remaining_hp.into(),
            e.damage_taken.into(),
            e.curr_cost.into(),
            e.chain_pos_from_top as i64,
            e.atk_delta.into(),
            e.cost_delta.into(),
            e.is_own.into(),
            e.is_resource_card.into(),
            e.is_exhausted.into(),
            maybe(e.summoning_sick),
            e.can_act_now.into(),
            e.is_face_down_hidden.into(),
            e.is_on_chain.into(),
            e.is_scoring_or_win_trigger.into(),
            maybe(e.controller_is_own),
            e.has_scored[0].into(),
            e.has_scored[1].into(),
            e.concealed_slots[0] as i64,
            e.concealed_slots[1] as i64,
            energy,
            power,
            maybe(e.can_afford),
            e.alternate_cost.into(),
            e.is_prompt_source.into(),
            e.incoming_chain_target_count as i64,
            maybe(e.zone_kind),
            maybe(e.chain_kind),
            e.is_reflexive.into(),
            maybe(e.selected_mode),
            maybe(e.turns_on_board),
            maybe(e.acted_count),
            e.counters.into(),
            e.keywords as i64,
            kind,
            aux,
            flags,
            e.stack_count.into(),
        ]);
        self.quotes
            .extend(e.quotes.iter().map(|&(a, b)| [i, a.into(), b.into()]));
        self.activation_quotes.extend(
            e.activation_quotes
                .iter()
                .map(|&(v, (a, b))| [i, v as i64, a.into(), b.into()]),
        );
        self.cost_modifiers.extend(e.cost_modifiers.iter().map(|m| {
            [
                i,
                m.beneficiary_is_own.into(),
                m.destination as i64,
                m.route.into(),
                m.resource.into(),
                m.amount.into(),
                m.floor.into(),
                m.once_per_turn.into(),
                m.consumed.into(),
            ]
        }));
        self.already_selected_order
            .extend(e.already_selected_order.iter().map(|&n| [i, n as i64]));
        self.produced_energy
            .extend(e.produced_energy.iter().map(|&n| [i, n.into()]));
        if let Some(h) = &t.event {
            if (h.is_draw || h.verb == Some(Verb::HideOrSet)) && h.card != HistoryCard::HiddenCard {
                return Err("unredacted draw or concealment in feat4 history".into());
            }
            let face = match h.card {
                HistoryCard::HiddenCard => -2,
                HistoryCard::None => -1,
                HistoryCard::Public(d) => d.into(),
            };
            self.history_event.push([
                i,
                h.is_draw.into(),
                h.verb.map_or(-1, |v| v as i64),
                h.actor_is_own.into(),
                h.turns_ago.into(),
                h.steps_ago.into(),
                h.phase_id.into(),
                h.is_chain_response.into(),
                face,
                h.cost_paid.into(),
                h.open_resources_after.into(),
                h.hand_size_after.into(),
                h.score_delta.into(),
                h.units_destroyed.into(),
            ]);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;

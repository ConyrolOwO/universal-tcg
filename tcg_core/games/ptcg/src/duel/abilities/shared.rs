//! A borrowed attack keeps its own printed name and index in the ballot,
//! but energy, attack locks and all resulting effects belong to the Active.
use super::{Ability::*, *};
impl<'p, R: SetupRandom> Duel<'p, R> {
    pub(in crate::duel) fn attack_code(active: EntityId, source: EntityId, index: u16) -> u16 {
        if active == source {
            index
        } else {
            ((source.0 + 1) << 8) | index
        }
    }
    pub(in crate::duel) fn read_attack(
        &self,
        active: EntityId,
        code: u16,
    ) -> Result<Attack<'p>, DuelError> {
        let source = if code < 256 {
            active
        } else {
            EntityId((code >> 8) - 1)
        };
        self.pokemon(source)?
            .attacks
            .get(usize::from(code & 255))
            .copied()
            .ok_or(DuelError::InvalidChoice)
    }
    pub(in crate::duel) fn shared_attacks(
        &self,
        seat: SeatId,
        active: EntityId,
        energy: &[Element],
        options: &mut Vec<Decision>,
    ) -> Result<(), DuelError> {
        let mut donors = vec![];
        if self.pokemon(active)?.ability == SharedAttack(1) {
            donors.extend_from_slice(self.members(seat, ZoneKind::Bench));
        }
        if self.holder_of(seat, SharedAttack(2)) {
            donors.extend_from_slice(self.evolution.layers(active));
        }
        for source in donors {
            if self.is_fossil(source) {
                continue;
            }
            for (index, &attack) in self.pokemon(source)?.attacks.iter().enumerate() {
                let code = Self::attack_code(active, source, index as u16);
                if self.combat.conditions[entity_index(active)].can_attack(self.turn.number, code)
                    && self.attack_payable(seat, active, attack, energy)?
                {
                    options.push(Decision::Attack {
                        source,
                        index: index as u16,
                    });
                }
            }
        }
        Ok(())
    }
}

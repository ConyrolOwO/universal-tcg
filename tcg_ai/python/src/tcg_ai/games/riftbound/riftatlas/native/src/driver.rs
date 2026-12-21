//! Attach closed-viewer feat4 proofs to the native replay adapter.
use crate::feat4_proof::{DecisionProof, prove_session_decision};
use bridge::riftbound::feat4::{Decklist, PublicHistory};
use bridge::riftbound::pack_store::LoadedPack;
use riftatlas_adapter::{driver::DecisionJournal, kernel_setup::TapeRng};
use tcg_core::SeatId;
use tcg_riftbound::duel::{RiftboundSession, SessionInput, SessionProgress, SessionRequest};

pub use riftatlas_adapter::driver::{DriverOptions, RecoverySite, RecoveryTrial};
pub type AnchoredProof = riftatlas_adapter::driver::AnchoredProof<DecisionProof>;
pub type DriverReport = riftatlas_adapter::driver::DriverReport<DecisionProof>;

struct Journal {
    pack: &'static LoadedPack,
    history: PublicHistory,
}

impl DecisionJournal for Journal {
    type Proof = DecisionProof;

    fn rejoin(&mut self) {
        self.history = PublicHistory::default();
    }

    fn submit(
        &mut self,
        session: &mut RiftboundSession<'_, TapeRng>,
        request: SessionRequest,
        input: &SessionInput,
        first: SeatId,
    ) -> Result<(DecisionProof, SessionProgress), String> {
        let (proof, path) =
            prove_session_decision(session, request, input, self.pack, first, &self.history)?;
        let progress = self.history.step(
            session,
            request,
            self.pack,
            Some(first),
            Decklist::UnknownToViewer,
            &path,
        )?;
        Ok((proof, progress))
    }
}

pub fn run_game(game: &str, options: &DriverOptions) -> Result<DriverReport, String> {
    run_branch(game, options, None)
}

pub fn run_branch(
    game: &str,
    options: &DriverOptions,
    trial: Option<&RecoveryTrial>,
) -> Result<DriverReport, String> {
    let path = crate::replay_path(game);
    let id = crate::game_id_from_path(&path);
    let (replay, _) = riftatlas_import::recon::decode_replay_file(&path)?;
    let pack = crate::load_pack()?;
    let journal = Journal {
        pack,
        history: PublicHistory::from_opening(),
    };
    riftatlas_adapter::driver::run_branch(id, replay, &pack.view, options, trial, journal)
}

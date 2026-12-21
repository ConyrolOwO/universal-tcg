#![forbid(unsafe_code)]

mod assets;
mod drafts;
mod events;
mod game;
mod http;
mod projection;

use std::path::Path;
use tcg_pack::read_pack;
use tcg_ptcg::ReproductionPool;

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let port = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => 8783,
        [flag, port] if flag == "--port" => port.parse::<u16>()?,
        _ => return Err("用法：tcg-ui [--port 端口号]".into()),
    };
    let assets = assets::Assets::load()?;
    let view = read_pack(&assets.pack)?;
    let pool = ReproductionPool::standard(&view)?;
    let catalog = projection::Catalog::load(&assets.ui, &assets.pack, &pool)?;
    assets.release.verify_cards(&catalog)?;
    let mut app = game::App::new(&view, pool, catalog)?;
    let dist = Path::new(env!("CARGO_MANIFEST_DIR")).join("../frontend/dist");
    http::serve(&mut app, &dist, port)
}

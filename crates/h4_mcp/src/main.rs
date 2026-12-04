use std::io;

use h4_mcp::mcp::run_stdio_server;
use h4_mcp::state::H4ServerState;

fn main() {
    let mut state = H4ServerState::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    if let Err(e) = run_stdio_server(stdin.lock(), stdout.lock(), &mut state) {
        eprintln!("[h4-mcp] fatal stdio error: {e}");
        std::process::exit(1);
    }
}

//! Chunks with a length in front, so a pipe is not a stream: one read can come
//! back with half of what was written.

use std::io::{self, Read, Write};

/// The largest chunk accepted. A safety net: four ASCII characters from a stray
/// `print()` read as a length of 2 GB, and hang the process with no message.
const MAX: usize = 256 * 1024 * 1024;

/// Sends a chunk. The `flush` is not optional: without it both sides wait.
pub fn send(to: &mut impl Write, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a {} MB chunk does not fit down a pipe (the cap is {} MB); \
                 what weighs that much goes through a store, not the wire",
                payload.len() / (1024 * 1024),
                MAX / (1024 * 1024)
            ),
        ));
    }
    to.write_all(&(payload.len() as u32).to_le_bytes())?;
    to.write_all(payload)?;
    to.flush()
}

/// Reads a whole chunk. `None` if the other side closed between chunks.
pub fn recv(from: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let mut header = [0u8; 4];
    match from.read_exact(&mut header) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let announced = u32::from_le_bytes(header) as usize;
    if announced > MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "the other side announced a {} MB chunk, which cannot be: usually \
                 something has written to the worker's `stdout` and we are reading \
                 that as a length. Check its stderr",
                announced / (1024 * 1024)
            ),
        ));
    }
    let mut payload = vec![0u8; announced];
    from.read_exact(&mut payload)?;
    Ok(Some(payload))
}

//! Source-defined scalar/chunk reads for the native GGUF header entry points.
//! The semantic parser remains in `raw`; this adapter changes only source I/O.
use std::io::{self, Read, Seek, SeekFrom};

pub(crate) struct SourceReader<F> {
    source: F,
    position: u64,
    end: u64,
    max_chunk: usize,
    stopped: bool,
}

impl<F> SourceReader<F> {
    pub(crate) fn new(source: F, max_chunk: usize, maximum: u64) -> Self {
        Self {
            source,
            position: 0,
            end: maximum,
            max_chunk: if max_chunk == 0 {
                usize::MAX
            } else {
                max_chunk
            },
            stopped: false,
        }
    }
}

impl<F: FnMut(u64, &mut [u8]) -> io::Result<usize>> Read for SourceReader<F> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        if self.stopped || output.is_empty() || output.len() as u64 > self.end - self.position {
            return Ok(0);
        }
        let mut total = 0;
        while total < output.len() {
            let requested = self.max_chunk.min(output.len() - total);
            let received = match (self.source)(self.position, &mut output[total..total + requested])
            {
                Ok(received) => received,
                Err(error) => {
                    self.stopped = true;
                    return Err(error);
                }
            };
            if received > requested {
                self.stopped = true;
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "GGUF source returned more bytes than requested",
                ));
            }
            // The complete output request fit in end-position, so advancing by
            // at most requested cannot overflow or exceed the declared source.
            self.position += received as u64;
            total += received;
            if received != requested {
                self.end = self.position;
                self.stopped = true;
                break;
            }
        }
        Ok(total)
    }
}

impl<F> Seek for SourceReader<F> {
    fn seek(&mut self, request: SeekFrom) -> io::Result<u64> {
        let position = match request {
            SeekFrom::Start(position) => Some(position),
            SeekFrom::Current(offset) => self.position.checked_add_signed(offset),
            SeekFrom::End(offset) => self.end.checked_add_signed(offset),
        };
        let position = position
            .filter(|&position| position <= self.end)
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "GGUF logical source seek is outside its bounds",
                )
            })?;
        self.position = position;
        Ok(position)
    }
}

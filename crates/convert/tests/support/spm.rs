pub fn vocabulary(prefix: bool) -> Vec<u8> {
    // SentencePiece ModelProto; Piece fields: bytes, F32 score and type.
    let mut result = Vec::new();
    for i in 0..128u8 {
        let (name, kind) = match i {
            0 => ("<pad>".to_owned(), 3),
            1 => ("<eos>".to_owned(), 3),
            2 => ("<bos>".to_owned(), 3),
            3 => ("<unk>".to_owned(), 2),
            4..=29 => (((b'a' + i - 4) as char).to_string(), 1),
            30 if prefix => (String::from("\u{2581}"), 1),
            _ => (format!("word{i}"), 1),
        };
        let mut entry = vec![10, name.len() as u8];
        entry.extend_from_slice(name.as_bytes());
        entry.push(21);
        entry.extend_from_slice(&(-f32::from(i)).to_le_bytes());
        entry.extend_from_slice(&[24, kind]);
        result.extend_from_slice(&[10, entry.len() as u8]);
        result.extend_from_slice(&entry);
    }
    result
}

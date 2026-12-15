//! Framing checks run even when the executable's target has no numerical oracle.
//! The separate native tests are responsible for executing the two C API profiles.
use llama_behavior::json::{self, Value};

fn array<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value.get(key).unwrap().as_array().unwrap()
}
fn integer(value: &Value) -> usize {
    usize::try_from(value.as_u64().unwrap()).unwrap()
}
fn field(value: &Value, key: &str) -> usize {
    integer(value.get(key).unwrap())
}
#[test]
fn threadpool_reference_captures_cover_every_stage_and_word_once() {
    let msvc = include_str!("../../../fixtures/ffi/threadpool/reference-msvc.json");
    let gnu = include_str!("../../../fixtures/ffi/threadpool/reference-gnu.json");
    assert_eq!(
        msvc, gnu,
        "the two independently archived schedule plans agree"
    );
    let bytes = [
        include_bytes!("../../../fixtures/ffi/threadpool/reference-msvc.bin").len(),
        include_bytes!("../../../fixtures/ffi/threadpool/reference-gnu.bin").len(),
    ];
    assert_eq!(bytes, [73_744 * 4; 2]);
    let plan = json::parse(msvc).unwrap();
    assert_eq!(
        array(&plan, "layout")
            .iter()
            .map(integer)
            .collect::<Vec<_>>(),
        [528, 4, 0, 512, 516, 520, 524, 525]
    );
    assert_eq!(array(&plan, "defaults").len(), 6);
    assert_eq!(array(&plan, "matches").len(), 9);
    let mut groups = [0; 2];
    let mut words = [0; 2];
    let mut offset = 0;
    for case in array(&plan, "cases") {
        let (family, width) = match case.get("family").and_then(Value::as_str) {
            Some("llama") => (0, 512),
            Some("bert") => (1, 4),
            _ => panic!("unexpected captured model family"),
        };
        groups[family] += 1;
        let settings = array(case, "settings");
        assert!(matches!(settings.len(), 6 | 8));
        let g = integer(&settings[0]);
        let b = integer(&settings[1]);
        assert_eq!(
            array(case, "configured")
                .iter()
                .map(integer)
                .collect::<Vec<_>>(),
            [g, b]
        );
        assert_eq!(
            case.get("generation_present").and_then(Value::as_bool),
            Some(integer(&settings[2]) != 0)
        );
        assert_eq!(
            case.get("batch_present").and_then(Value::as_bool),
            Some(integer(&settings[3]) != 0)
        );
        let stages = array(case, "stages");
        assert_eq!(stages.len(), 5);
        for (index, stage) in stages.iter().enumerate() {
            assert_eq!(field(stage, "stage"), index);
            assert_eq!(field(stage, "status"), 0);
            assert_eq!(field(stage, "offset"), offset);
            let expected = if index < 2 { [g, b] } else { [b, g] };
            assert_eq!(
                array(stage, "configured")
                    .iter()
                    .map(integer)
                    .collect::<Vec<_>>(),
                expected
            );
            let count = array(stage, "tokens").len() * width;
            assert_eq!(field(stage, "count"), count);
            offset += count * 4;
            words[family] += count;
        }
    }
    assert_eq!(groups, [13, 12]);
    assert_eq!(words, [73_216, 528]);
    assert_eq!(bytes, [offset; 2]);
}

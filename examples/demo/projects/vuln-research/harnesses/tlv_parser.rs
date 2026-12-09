#![no_main]
use libfuzzer_sys::fuzz_target;

// One fixed call sequence: open a reader, parse every record, free the reader.
fuzz_target!(|data: &[u8]| unsafe {
    let reader = tlv_sys::tlv_reader_new(data.as_ptr(), data.len());
    while tlv_sys::tlv_next(reader) == 0 {}
    tlv_sys::tlv_reader_free(reader);
});

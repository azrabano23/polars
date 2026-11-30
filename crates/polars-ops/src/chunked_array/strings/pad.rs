use polars_compute::utf8::utf8_len;
use polars_core::prelude::arity::broadcast_binary_elementwise;
use polars_core::prelude::{StringChunked, UInt64Chunked};
use polars_error::{PolarsError, PolarsResult, polars_ensure};

/// Number of fill characters needed to pad `s` to `length` characters, or
/// `None` if `s` is already long enough.
///
/// Errors if the padded string would not fit in a single string value.
fn padding_len(s: &str, length: u64, fill_char: char) -> PolarsResult<Option<usize>> {
    let n_chars = utf8_len(s.as_bytes()) as u64;
    if length <= n_chars {
        return Ok(None);
    }
    let padding = length - n_chars;
    let n_bytes = padding
        .checked_mul(fill_char.len_utf8() as u64)
        .and_then(|n| n.checked_add(s.len() as u64));
    polars_ensure!(
        n_bytes.is_some_and(|n| n <= u32::MAX as u64),
        InvalidOperation:
        "cannot pad string to {} characters, the result would exceed the maximum string size of {} bytes",
        length, u32::MAX
    );
    Ok(Some(padding as usize))
}

fn pad_fn<'a>(
    s: Option<&'a str>,
    length: Option<u64>,
    buf: &mut String,
    fill_char: char,
    pad_start: bool,
) -> PolarsResult<Option<&'a str>> {
    if let (Some(s), Some(length)) = (s, length) {
        let Some(padding) = padding_len(s, length, fill_char)? else {
            return Ok(Some(s));
        };
        buf.clear();
        if !pad_start {
            buf.push_str(s);
        }
        buf.extend(std::iter::repeat_n(fill_char, padding));
        if pad_start {
            buf.push_str(s);
        }
        // extend lifetime
        // lifetime is bound to 'a
        let slice = buf.as_str();
        Ok(Some(unsafe { std::mem::transmute::<&str, &'a str>(slice) }))
    } else {
        Ok(None)
    }
}

fn zfill_fn<'a>(
    s: Option<&'a str>,
    length: Option<u64>,
    buf: &mut String,
) -> PolarsResult<Option<&'a str>> {
    if let (Some(s), Some(length)) = (s, length) {
        let Some(padding) = padding_len(s, length, '0')? else {
            return Ok(Some(s));
        };
        buf.clear();
        // The sign stays in front of the padding.
        let (sign, digits) = match s.as_bytes().first() {
            Some(b'-' | b'+') => s.split_at(1),
            _ => ("", s),
        };
        buf.push_str(sign);
        buf.extend(std::iter::repeat_n('0', padding));
        buf.push_str(digits);
        // extend lifetime
        // lifetime is bound to 'a
        let slice = buf.as_str();
        Ok(Some(unsafe { std::mem::transmute::<&str, &'a str>(slice) }))
    } else {
        Ok(None)
    }
}

/// Applies a fallible padding function elementwise. On error the element is
/// left null, so nothing is built for it, and the first error is returned.
fn try_pad<F>(ca: &StringChunked, length: &UInt64Chunked, mut f: F) -> PolarsResult<StringChunked>
where
    F: for<'a> FnMut(Option<&'a str>, Option<u64>) -> PolarsResult<Option<&'a str>>,
{
    fn infer<F: for<'a> FnMut(Option<&'a str>, Option<u64>) -> Option<&'a str>>(f: F) -> F where {
        f
    }
    let mut err: Option<PolarsError> = None;
    let out = broadcast_binary_elementwise(
        ca,
        length,
        infer(|opt_s, opt_len| {
            if err.is_some() {
                return None;
            }
            f(opt_s, opt_len).unwrap_or_else(|e| {
                err = Some(e);
                None
            })
        }),
    );
    match err {
        Some(e) => Err(e),
        None => Ok(out),
    }
}

pub(super) fn zfill(ca: &StringChunked, length: &UInt64Chunked) -> PolarsResult<StringChunked> {
    // amortize allocation
    let mut buf = String::new();
    try_pad(ca, length, |opt_s, opt_len| {
        zfill_fn(opt_s, opt_len, &mut buf)
    })
}

pub(super) fn pad_start(
    ca: &StringChunked,
    length: &UInt64Chunked,
    fill_char: char,
) -> PolarsResult<StringChunked> {
    // amortize allocation
    let mut buf = String::new();
    try_pad(ca, length, |opt_s, opt_len| {
        pad_fn(opt_s, opt_len, &mut buf, fill_char, true)
    })
}

pub(super) fn pad_end(
    ca: &StringChunked,
    length: &UInt64Chunked,
    fill_char: char,
) -> PolarsResult<StringChunked> {
    // amortize allocation
    let mut buf = String::new();
    try_pad(ca, length, |opt_s, opt_len| {
        pad_fn(opt_s, opt_len, &mut buf, fill_char, false)
    })
}

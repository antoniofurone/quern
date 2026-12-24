//! Minimal JSON parser (a subset sufficient for `config.json`, `vocab.json`
//! and the `model.safetensors` header) plus a serializer (`to_string`,
//! added for #56: logging a detected tool call's parsed arguments back out
//! as JSON): no external dependency.

use std::collections::HashMap;

#[derive(Debug, Clone)]
#[cfg_attr(test, derive(PartialEq))]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Value>),
    Obj(HashMap<String, Value>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64().map(|n| n as usize)
    }

    pub fn as_obj(&self) -> Option<&HashMap<String, Value>> {
        match self {
            Value::Obj(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_obj().and_then(|o| o.get(key))
    }
}

/// Serializes `v` back to a JSON string. `Value::Obj`'s key order is
/// whatever `HashMap` iterates in -- not stable across runs, and not
/// meant to be: this exists to log a parsed tool call's arguments
/// (#56) in a readable form, not to round-trip byte-for-byte or produce
/// deterministic output for comparison.
pub fn to_string(v: &Value) -> String {
    let mut out = String::new();
    write_value(v, &mut out);
    out
}

fn write_value(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Num(n) => out.push_str(&n.to_string()),
        Value::Str(s) => {
            out.push('"');
            write_escaped(s, out);
            out.push('"');
        }
        Value::Arr(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(item, out);
            }
            out.push(']');
        }
        Value::Obj(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push('"');
                write_escaped(k, out);
                out.push('"');
                out.push(':');
                write_value(v, out);
            }
            out.push('}');
        }
    }
}

fn write_escaped(s: &str, out: &mut String) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\r' => out.push_str("\\r"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

/// Parses a complete JSON document. Errors reported as a string (line/column
/// not tracked: not needed for the small, machine-generated files we read).
pub fn parse(src: &str) -> Result<Value, String> {
    let chars: Vec<char> = src.chars().collect();
    let mut p = Parser { c: &chars, i: 0 };
    p.skip_ws();
    let v = p.parse_value()?;
    p.skip_ws();
    Ok(v)
}

struct Parser<'a> {
    c: &'a [char],
    i: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let ch = self.peek();
        if ch.is_some() {
            self.i += 1;
        }
        ch
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(' ' | '\t' | '\n' | '\r')) {
            self.i += 1;
        }
    }

    fn expect(&mut self, ch: char) -> Result<(), String> {
        match self.bump() {
            Some(c) if c == ch => Ok(()),
            other => Err(format!("atteso '{ch}', trovato {other:?} a pos {}", self.i)),
        }
    }

    fn parse_value(&mut self) -> Result<Value, String> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_obj(),
            Some('[') => self.parse_arr(),
            Some('"') => self.parse_str().map(Value::Str),
            Some('t') => self.parse_lit("true", Value::Bool(true)),
            Some('f') => self.parse_lit("false", Value::Bool(false)),
            Some('n') => self.parse_lit("null", Value::Null),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_num(),
            other => Err(format!("valore inatteso {other:?} a pos {}", self.i)),
        }
    }

    fn parse_lit(&mut self, lit: &str, val: Value) -> Result<Value, String> {
        for want in lit.chars() {
            self.expect(want)?;
        }
        Ok(val)
    }

    fn parse_obj(&mut self) -> Result<Value, String> {
        self.expect('{')?;
        let mut map = HashMap::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.i += 1;
            return Ok(Value::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            self.expect(':')?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some('}') => break,
                other => return Err(format!("atteso ',' o '}}' nell'oggetto, trovato {other:?}")),
            }
        }
        Ok(Value::Obj(map))
    }

    fn parse_arr(&mut self) -> Result<Value, String> {
        self.expect('[')?;
        let mut out = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.i += 1;
            return Ok(Value::Arr(out));
        }
        loop {
            let val = self.parse_value()?;
            out.push(val);
            self.skip_ws();
            match self.bump() {
                Some(',') => continue,
                Some(']') => break,
                other => return Err(format!("atteso ',' o ']' nell'array, trovato {other:?}")),
            }
        }
        Ok(Value::Arr(out))
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect('"')?;
        let mut out = String::new();
        loop {
            match self.bump() {
                None => return Err("stringa non terminata".to_string()),
                Some('"') => break,
                Some('\\') => match self.bump() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('n') => out.push('\n'),
                    Some('t') => out.push('\t'),
                    Some('r') => out.push('\r'),
                    Some('b') => out.push('\u{8}'),
                    Some('f') => out.push('\u{c}'),
                    Some('u') => {
                        let cp = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&cp) {
                            // high surrogate: must be followed by a low \uXXXX
                            self.expect('\\')?;
                            self.expect('u')?;
                            let low = self.parse_hex4()?;
                            let c = 0x10000
                                + (cp - 0xD800) * 0x400
                                + (low.wrapping_sub(0xDC00));
                            out.push(char::from_u32(c).unwrap_or('\u{FFFD}'));
                        } else {
                            out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => return Err(format!("escape sconosciuto \\{other:?}")),
                },
                Some(c) => out.push(c),
            }
        }
        Ok(out)
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut v = 0u32;
        for _ in 0..4 {
            let c = self.bump().ok_or("escape \\u incompleto")?;
            v = v * 16 + c.to_digit(16).ok_or("cifra esadecimale non valida")?;
        }
        Ok(v)
    }

    fn parse_num(&mut self) -> Result<Value, String> {
        let start = self.i;
        if self.peek() == Some('-') {
            self.i += 1;
        }
        while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
            self.i += 1;
        }
        if self.peek() == Some('.') {
            self.i += 1;
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        if matches!(self.peek(), Some('e' | 'E')) {
            self.i += 1;
            if matches!(self.peek(), Some('+' | '-')) {
                self.i += 1;
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.i += 1;
            }
        }
        let s: String = self.c[start..self.i].iter().collect();
        s.parse::<f64>().map(Value::Num).map_err(|e| format!("numero non valido '{s}': {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_scalars() {
        assert_eq!(parse("null").unwrap().as_str(), None);
        assert_eq!(parse("true").unwrap().as_f64(), None); // Bool has no as_f64
        assert_eq!(parse("42").unwrap().as_f64(), Some(42.0));
        assert_eq!(parse("-3.5e2").unwrap().as_f64(), Some(-350.0));
        assert_eq!(parse("\"hi\"").unwrap().as_str(), Some("hi"));
    }

    #[test]
    fn parses_string_escapes_including_unicode_surrogate_pair() {
        let v = parse(r#""a\n\t\"\u00e9\ud83d\ude00""#).unwrap();
        assert_eq!(v.as_str(), Some("a\n\t\"\u{e9}\u{1f600}"));
    }

    #[test]
    fn parses_nested_object_and_array() {
        let v = parse(r#"{"a": [1, 2, {"b": "c"}], "d": null}"#).unwrap();
        let a = v.get("a").unwrap().as_arr().unwrap();
        assert_eq!(a[0].as_f64(), Some(1.0));
        assert_eq!(a[2].get("b").unwrap().as_str(), Some("c"));
        assert!(v.get("d").unwrap().as_str().is_none());
        assert!(v.get("missing").is_none());
    }

    #[test]
    fn parses_empty_object_and_array() {
        assert!(parse("{}").unwrap().as_obj().unwrap().is_empty());
        assert!(parse("[]").unwrap().as_arr().unwrap().is_empty());
    }

    #[test]
    fn as_usize_truncates_floats() {
        assert_eq!(parse("1024.0").unwrap().as_usize(), Some(1024));
    }

    #[test]
    fn rejects_malformed_input() {
        assert!(parse("{\"a\": }").is_err());
        assert!(parse("[1, 2").is_err());
        assert!(parse("\"unterminated").is_err());
        assert!(parse("not json").is_err());
    }

    #[test]
    fn to_string_serializes_scalars() {
        assert_eq!(to_string(&Value::Null), "null");
        assert_eq!(to_string(&Value::Bool(true)), "true");
        assert_eq!(to_string(&Value::Num(42.0)), "42");
        assert_eq!(to_string(&Value::Str("hi\n\"there\"".to_string())), "\"hi\\n\\\"there\\\"\"");
    }

    #[test]
    fn to_string_serializes_arrays_and_single_key_objects() {
        // Only single-key objects here: HashMap iteration order isn't
        // stable, so a multi-key object's exact string isn't meaningful to
        // assert on directly (see the round-trip test below for that case).
        assert_eq!(to_string(&parse("[1, \"a\", null, true]").unwrap()), "[1,\"a\",null,true]");
        assert_eq!(to_string(&parse(r#"{"name": "get_weather"}"#).unwrap()), r#"{"name":"get_weather"}"#);
    }

    /// For a multi-key object, parse -> serialize -> parse must reach the
    /// same value again, even though the serialized key order isn't itself
    /// asserted (see `to_string`'s own doc comment for why).
    #[test]
    fn to_string_round_trips_through_parse_for_multi_key_objects() {
        let original = parse(r#"{"name": "f", "arguments": {"a": 1, "b": [true, null]}}"#).unwrap();
        let reparsed = parse(&to_string(&original)).unwrap();
        assert_eq!(reparsed.get("name").unwrap().as_str(), Some("f"));
        let args = reparsed.get("arguments").unwrap();
        assert_eq!(args.get("a").unwrap().as_f64(), Some(1.0));
        assert_eq!(args.get("b").unwrap().as_arr().unwrap().len(), 2);
    }
}

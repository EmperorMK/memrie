// Keyed facts with certain-answer semantics, inspired by CertMem
// (arXiv 2612.24625): conflict decisions belong to database semantics,
// not to a model picking a winner.
//
// Each write appends a version of (scope, key). Versions are ordered by
// a partial priority: higher trust dominates, at equal trust a later
// valid_from dominates, and at equal trust an undated version is
// incomparable with a dated one. Arrival order (recorded_at) never
// decides anything, so the answer is independent of write order.
//
// The certain answer takes the maximal versions (dominated by no other
// version). If they all agree on one value, that value is determined.
// If they are all tombstones, the key is determined not stored.
// Otherwise the answer is undetermined and the maximal conflicting
// versions are returned as evidence. No silent winner is ever picked.

use std::sync::Arc;

use serde::Serialize;

use crate::store::{KeyedRow, Store};
use crate::util::{days_from_civil, fnv64, now_epoch};

#[derive(Debug, Clone, Serialize)]
pub struct FactVersion {
    pub id: String,
    pub scope: String,
    pub key: String,
    pub value: Option<String>,
    pub tombstone: bool,
    pub source: String,
    pub trust: i64,
    pub valid_from: Option<i64>,
    pub recorded_at: i64,
}

impl From<KeyedRow> for FactVersion {
    fn from(r: KeyedRow) -> Self {
        FactVersion {
            id: r.id,
            scope: r.scope,
            key: r.key,
            value: r.value,
            tombstone: r.tombstone != 0,
            source: r.source,
            trust: r.trust,
            valid_from: r.valid_from,
            recorded_at: r.recorded_at,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CertainAnswer {
    pub scope: String,
    pub key: String,
    /// "determined", "not_stored", or "undetermined".
    pub status: String,
    pub value: Option<String>,
    pub reason: String,
    /// The maximal versions the answer rests on.
    pub evidence: Vec<FactVersion>,
}

/// Partial priority: does version `a` dominate version `b`?
/// Higher trust wins. At equal trust, a later valid_from wins when both
/// versions are dated. An undated version at equal trust is
/// incomparable with a dated one, and two undated versions at equal
/// trust are incomparable with each other.
pub fn dominates(a: &FactVersion, b: &FactVersion) -> bool {
    if a.trust != b.trust {
        return a.trust > b.trust;
    }
    match (a.valid_from, b.valid_from) {
        (Some(av), Some(bv)) => av > bv,
        _ => false,
    }
}

/// Versions dominated by no other version in the set. These are the
/// versions that survive in some preferred repair.
pub fn maximal(versions: &[FactVersion]) -> Vec<FactVersion> {
    versions
        .iter()
        .filter(|v| !versions.iter().any(|other| dominates(other, v)))
        .cloned()
        .collect()
}

/// Certain answer over a version set. Pure function of the set, so the
/// result cannot depend on insertion order.
pub fn certain_answer(scope: &str, key: &str, versions: &[FactVersion]) -> CertainAnswer {
    let evidence = maximal(versions);
    if evidence.is_empty() {
        return CertainAnswer {
            scope: scope.to_string(),
            key: key.to_string(),
            status: "not_stored".to_string(),
            value: None,
            reason: "no versions stored for this key".to_string(),
            evidence,
        };
    }
    if evidence.iter().all(|v| v.tombstone) {
        return CertainAnswer {
            scope: scope.to_string(),
            key: key.to_string(),
            status: "not_stored".to_string(),
            value: None,
            reason: "every maximal version is a deletion tombstone".to_string(),
            evidence,
        };
    }
    let first = &evidence[0];
    if !first.tombstone
        && evidence
            .iter()
            .all(|v| !v.tombstone && v.value == first.value)
    {
        return CertainAnswer {
            scope: scope.to_string(),
            key: key.to_string(),
            status: "determined".to_string(),
            value: first.value.clone(),
            reason: if evidence.len() == 1 {
                "one maximal version".to_string()
            } else {
                "all maximal versions agree".to_string()
            },
            evidence,
        };
    }
    CertainAnswer {
        scope: scope.to_string(),
        key: key.to_string(),
        status: "undetermined".to_string(),
        value: None,
        reason: "maximal versions conflict and none dominates the others \
                 under trust and valid time, so the stored evidence does \
                 not determine a single value"
            .to_string(),
        evidence,
    }
}

/// Parse a valid-from input: epoch seconds, YYYY-MM-DD, or
/// YYYY-MM-DDTHH:MM:SS with optional trailing Z (UTC).
pub fn parse_valid_from(s: &str) -> Result<i64, String> {
    let s = s.trim();
    if let Ok(epoch) = s.parse::<i64>() {
        return Ok(epoch);
    }
    let (date, time) = match s.split_once('T') {
        Some((d, t)) => (d, Some(t.trim_end_matches('Z'))),
        None => (s, None),
    };
    let parts: Vec<&str> = date.split('-').collect();
    if parts.len() != 3 {
        return Err(format!("invalid valid-from date: {}", s));
    }
    let y: i64 = parts[0]
        .parse()
        .map_err(|_| format!("invalid year in {}", s))?;
    let m: u32 = parts[1]
        .parse()
        .map_err(|_| format!("invalid month in {}", s))?;
    let d: u32 = parts[2]
        .parse()
        .map_err(|_| format!("invalid day in {}", s))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(format!("invalid valid-from date: {}", s));
    }
    let mut secs = days_from_civil(y, m, d) * 86400;
    if let Some(t) = time {
        let tp: Vec<&str> = t.split(':').collect();
        if tp.len() != 3 {
            return Err(format!("invalid valid-from time: {}", s));
        }
        let hh: i64 = tp[0]
            .parse()
            .map_err(|_| format!("invalid hour in {}", s))?;
        let mm: i64 = tp[1]
            .parse()
            .map_err(|_| format!("invalid minute in {}", s))?;
        let ss: i64 = tp[2]
            .split('.')
            .next()
            .unwrap_or("0")
            .parse()
            .map_err(|_| format!("invalid second in {}", s))?;
        secs += hh * 3600 + mm * 60 + ss;
    }
    Ok(secs)
}

pub struct KeyedMemory {
    store: Arc<dyn Store>,
}

impl KeyedMemory {
    pub fn new(store: Arc<dyn Store>) -> Self {
        KeyedMemory { store }
    }

    fn insert(
        &self,
        scope: &str,
        key: &str,
        value: Option<&str>,
        tombstone: bool,
        source: &str,
        trust: i64,
        valid_from: Option<i64>,
    ) -> FactVersion {
        let recorded_at = now_epoch();
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let id = fnv64(&format!(
            "keyed|{}|{}|{:?}|{}|{}|{}|{:?}|{}",
            scope, key, value, tombstone, source, trust, valid_from, nanos
        ));
        let row = KeyedRow {
            id,
            scope: scope.to_string(),
            key: key.to_string(),
            value: value.map(|v| v.to_string()),
            tombstone: if tombstone { 1 } else { 0 },
            source: source.to_string(),
            trust,
            valid_from,
            recorded_at,
        };
        self.store.keyed_insert(&row);
        FactVersion::from(row)
    }

    pub fn set(
        &self,
        scope: &str,
        key: &str,
        value: &str,
        source: &str,
        trust: i64,
        valid_from: Option<i64>,
    ) -> FactVersion {
        self.insert(scope, key, Some(value), false, source, trust, valid_from)
    }

    pub fn delete(
        &self,
        scope: &str,
        key: &str,
        source: &str,
        trust: i64,
        valid_from: Option<i64>,
    ) -> FactVersion {
        self.insert(scope, key, None, true, source, trust, valid_from)
    }

    pub fn history(&self, scope: &str, key: &str) -> Vec<FactVersion> {
        self.store
            .keyed_versions(scope, key)
            .into_iter()
            .map(FactVersion::from)
            .collect()
    }

    pub fn get(&self, scope: &str, key: &str) -> CertainAnswer {
        certain_answer(scope, key, &self.history(scope, key))
    }

    /// Certain answers for every stored (scope, key), sorted. Used by
    /// the context builder.
    pub fn all_answers(&self, limit: usize) -> Vec<CertainAnswer> {
        self.store
            .keyed_keys(limit)
            .into_iter()
            .map(|(scope, key)| self.get(&scope, &key))
            .collect()
    }
}

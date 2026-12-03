#![forbid(unsafe_code)]
#![allow(clippy::needless_return)]

//! 411 — standalone artificial mind for simulated entities.
//!
//! Build and test without Cargo:
//!   rustc --edition=2021 --crate-type lib 411.rs -o lib411.rlib
//!   rustc --edition=2021 --test 411.rs -o 411-tests && ./411-tests
//!
//! The host simulation supplies senses and a body-affordance catalogue. The
//! mind observes, learns, predicts, and returns ranked body-action intentions.
//! It does not execute actions or depend on an external model or crate.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

const STATE_MAGIC: &[u8; 8] = b"411MIND\0";
const STATE_VERSION: u32 = 2;
const EVENT_MAGIC: &[u8; 4] = b"411E";
const MAX_EVENT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_DECODE_ITEMS: usize = 10_000_000;
const CONCEPT_SIMILARITY_THRESHOLD: f32 = 0.78;
const ASSOCIATION_WINDOW: usize = 4;
const DEFAULT_TOP_ACTIONS: usize = 4;

pub mod types {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub enum Modality { Vision, Hearing, Touch, Proprioception, Interoception, Language, Social, Other }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct SenseDescriptor { pub id: String, pub modality: Modality }

    impl SenseDescriptor {
        pub fn new(id: impl Into<String>, modality: Modality) -> Self { Self { id: id.into(), modality } }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub enum FeatureValue { Number(f32), Flag(bool), Text(String), EntityRef(String) }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Feature { pub name: String, pub value: FeatureValue }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Observation {
        pub tick: u64,
        pub sense_id: String,
        pub subject: String,
        pub features: Vec<Feature>,
    }

    impl Observation {
        pub fn new(tick: u64, sense_id: impl Into<String>) -> Self {
            Self { tick, sense_id: sense_id.into(), subject: String::new(), features: Vec::new() }
        }
        pub fn for_subject(mut self, subject: impl Into<String>) -> Self { self.subject = subject.into(); self }
        pub fn number(mut self, name: impl Into<String>, value: f32) -> Self {
            self.features.push(Feature { name: name.into(), value: FeatureValue::Number(value) }); self
        }
        pub fn flag(mut self, name: impl Into<String>, value: bool) -> Self {
            self.features.push(Feature { name: name.into(), value: FeatureValue::Flag(value) }); self
        }
        pub fn text(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
            self.features.push(Feature { name: name.into(), value: FeatureValue::Text(value.into()) }); self
        }
        /// Add a typed relation from this observation's subject to another entity.
        pub fn entity_ref(mut self, predicate: impl Into<String>, target: impl Into<String>) -> Self {
            self.features.push(Feature { name: predicate.into(), value: FeatureValue::EntityRef(target.into()) }); self
        }
    }

    /// Describes an action the simulated body can perform. Positive drive
    /// effects mean the action is expected to reduce the named drive.
    #[derive(Clone, Debug, PartialEq)]
    pub struct ActionAffordance {
        pub id: String,
        pub description: String,
        pub tags: Vec<String>,
        pub effort: f32,
        pub risk: f32,
        pub drive_effects: BTreeMap<String, f32>,
    }

    impl ActionAffordance {
        pub fn new(id: impl Into<String>, description: impl Into<String>) -> Self {
            Self { id: id.into(), description: description.into(), tags: Vec::new(),
                effort: 0.0, risk: 0.0, drive_effects: BTreeMap::new() }
        }
        pub fn tagged(mut self, tag: impl Into<String>) -> Self { self.tags.push(tag.into()); self }
        pub fn effort(mut self, value: f32) -> Self { self.effort = finite_nonnegative(value); self }
        pub fn risk(mut self, value: f32) -> Self { self.risk = finite_nonnegative(value); self }
        pub fn satisfies(mut self, drive: impl Into<String>, amount: f32) -> Self {
            self.drive_effects.insert(drive.into(), finite_or_zero(amount)); self
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct ActionIntent { pub action_id: String, pub score: f32, pub predicted_novelty: f32, pub learned_value: f32, pub neural_value: f32 }

    #[derive(Clone, Debug, PartialEq)]
    pub struct MindOutput {
        /// Ranked strongest first. The host normally executes the first intent,
        /// then returns the observed consequence on the next tick.
        pub intents: Vec<ActionIntent>,
        pub focus_concept: Option<u64>,
        pub prediction_error: Option<f32>,
        pub concepts_activated: usize,
    }

    /// One immutable observation recovered from the hippocampal event journal.
    /// Sequence is the durable append order; observation.tick is host-supplied time.
    #[derive(Clone, Debug, PartialEq)]
    pub struct EpisodicRecord {
        pub sequence: u64,
        pub observation: Observation,
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct EpisodicMemoryStats {
        pub event_count: u64,
        pub byte_len: u64,
        pub first_tick: Option<u64>,
        pub last_tick: Option<u64>,
        /// Bytes removed from a structurally incomplete trailing frame during this open.
        pub recovered_tail_bytes: u64,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct MindStats {
        pub ticks: u64,
        pub concepts: usize,
        pub entities: usize,
        pub attributes: usize,
        pub relations: usize,
        pub associations: usize,
        pub known_words: usize,
        pub experiences_recorded: u64,
        pub journal_events: u64,
        pub journal_bytes: u64,
        pub journal_recovered_tail_bytes: u64,
        pub prediction_error: Option<f32>,
        pub adaptive_learning_rate: f64,
        pub structural_growth_events: u64,
        pub neural_units: usize,
        pub neural_parameters: usize,
        pub neural_growth_events: u64,
    }

    pub(crate) fn finite_or_zero(value: f32) -> f32 { if value.is_finite() { value } else { 0.0 } }
    pub(crate) fn finite_nonnegative(value: f32) -> f32 { finite_or_zero(value).max(0.0) }
}

pub mod learning {
    /// Feedback-controlled plasticity. There is no configured upper learning
    /// rate: repeated improvement keeps increasing log_rate. The update rule
    /// itself saturates smoothly to prevent numerical overshoot.
    #[derive(Clone, Debug)]
    pub struct MetaLearner {
        pub(crate) log_rate: f64,
        pub(crate) error_average: Option<f64>,
        pub(crate) improvements: u64,
        pub(crate) regressions: u64,
    }

    impl Default for MetaLearner {
        fn default() -> Self {
            Self { log_rate: 0.05_f64.ln(), error_average: None, improvements: 0, regressions: 0 }
        }
    }

    impl MetaLearner {
        pub fn learning_rate(&self) -> f64 { self.log_rate.exp() }

        /// Improve or contract plasticity based on observed prediction error.
        pub fn observe_error(&mut self, error: f64) {
            if !error.is_finite() || error < 0.0 { return; }
            match self.error_average {
                None => self.error_average = Some(error),
                Some(previous) => {
                    if error + 1.0e-9 < previous {
                        self.log_rate += 0.035;
                        self.improvements = self.improvements.saturating_add(1);
                    } else if error > previous * 1.02 + 1.0e-9 {
                        self.log_rate -= 0.12;
                        self.regressions = self.regressions.saturating_add(1);
                    } else {
                        self.log_rate += 0.002;
                    }
                    self.error_average = Some(previous * 0.9 + error * 0.1);
                }
            }
        }

        /// Adaptive saturating update. The learning rate can grow beyond its
        /// initial value; this transfer function keeps individual steps finite.
        pub fn plastic_step(&self, error: f64) -> f64 {
            if !error.is_finite() || error == 0.0 { return 0.0; }
            let rate = self.learning_rate();
            if !rate.is_finite() { return error.signum(); }
            let product = error.abs() * rate;
            if !product.is_finite() { return error.signum(); }
            error * rate / (1.0 + product)
        }

        pub fn growth_pressure(&self, error: f64, threshold: f64) -> bool {
            error.is_finite() && error > threshold && self.regressions > self.improvements / 2
        }
    }

    #[derive(Clone, Debug, Default)]
    pub struct StructuralPlasticity { pub growth_events: u64, pub last_growth_tick: u64 }

    impl StructuralPlasticity {
        pub fn record_growth(&mut self, tick: u64) {
            self.growth_events = self.growth_events.saturating_add(1);
            self.last_growth_tick = tick;
        }
    }
}

pub mod substrate {
    use super::*;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum NodeKind { Percept, Word, Meta }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct SparseVector { pub values: BTreeMap<u64, f32> }

    impl SparseVector {
        pub fn add(&mut self, key: u64, value: f32) {
            if !value.is_finite() || value == 0.0 { return; }
            let entry = self.values.entry(key).or_insert(0.0);
            *entry += value;
            if !entry.is_finite() { *entry = 0.0; }
        }

        pub fn normalize(&mut self) {
            let norm = self.values.values().map(|v| (*v as f64) * (*v as f64)).sum::<f64>().sqrt();
            if norm > 0.0 && norm.is_finite() {
                for value in self.values.values_mut() { *value = (*value as f64 / norm) as f32; }
            }
        }

        pub fn cosine(&self, other: &Self) -> f32 {
            let (small, large) = if self.values.len() <= other.values.len() { (&self.values, &other.values) } else { (&other.values, &self.values) };
            let dot = small.iter().filter_map(|(key, value)| large.get(key).map(|v| *value as f64 * *v as f64)).sum::<f64>();
            let a = self.values.values().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            let b = other.values.values().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
            if a == 0.0 || b == 0.0 { 0.0 } else { (dot / (a * b)) as f32 }
        }

        pub fn delta(after: &Self, before: &Self) -> Self {
            let mut result = Self::default();
            for (key, value) in &after.values { result.add(*key, *value); }
            for (key, value) in &before.values { result.add(*key, -*value); }
            result
        }

        pub fn mean_error(&self, other: &Self) -> f32 {
            let mut keys = std::collections::BTreeSet::new();
            keys.extend(self.values.keys().copied());
            keys.extend(other.values.keys().copied());
            if keys.is_empty() { return 0.0; }
            let sum = keys.iter().map(|key| {
                let a = self.values.get(key).copied().unwrap_or(0.0) as f64;
                let b = other.values.get(key).copied().unwrap_or(0.0) as f64;
                (a - b).powi(2)
            }).sum::<f64>();
            (sum / keys.len() as f64).sqrt() as f32
        }

        pub fn move_toward(&mut self, target: &Self, meta: &learning::MetaLearner) {
            let mut keys = std::collections::BTreeSet::new();
            keys.extend(self.values.keys().copied());
            keys.extend(target.values.keys().copied());
            for key in keys {
                let current = self.values.get(&key).copied().unwrap_or(0.0) as f64;
                let desired = target.values.get(&key).copied().unwrap_or(0.0) as f64;
                let next = current + meta.plastic_step(desired - current);
                if next.abs() < 1.0e-7 { self.values.remove(&key); }
                else if next.is_finite() { self.values.insert(key, next as f32); }
            }
        }
    }

    #[derive(Clone, Debug)]
    pub(crate) struct Concept {
        pub id: u64,
        pub label: String,
        pub kind: NodeKind,
        pub prototype: SparseVector,
        pub observations: u64,
        pub activation: f32,
        pub last_seen: u64,
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct ConceptNetwork {
        pub next_id: u64,
        pub nodes: BTreeMap<u64, Concept>,
        pub edges: BTreeMap<(u64, u64), f32>,
    }

    impl ConceptNetwork {
        pub fn observe(&mut self, vector: SparseVector, tick: u64, meta: &learning::MetaLearner) -> Option<u64> {
            if vector.values.is_empty() { return None; }
            let mut best: Option<(u64, f32)> = None;
            for (id, node) in &self.nodes {
                if node.kind != NodeKind::Percept { continue; }
                let similarity = node.prototype.cosine(&vector);
                if best.map(|(_, value)| similarity > value).unwrap_or(true) { best = Some((*id, similarity)); }
            }
            let id = match best {
                Some((id, similarity)) if similarity >= CONCEPT_SIMILARITY_THRESHOLD => {
                    if let Some(node) = self.nodes.get_mut(&id) {
                        node.prototype.move_toward(&vector, meta);
                        node.observations = node.observations.saturating_add(1);
                        node.activation = 1.0;
                        node.last_seen = tick;
                    }
                    id
                }
                _ => self.insert_node(format!("percept:{}", self.next_id), NodeKind::Percept, vector, tick),
            };
            Some(id)
        }

        pub fn exact_node(&mut self, label: String, kind: NodeKind, vector: SparseVector, tick: u64) -> u64 {
            self.insert_node(label, kind, vector, tick)
        }

        fn insert_node(&mut self, label: String, kind: NodeKind, vector: SparseVector, tick: u64) -> u64 {
            self.next_id = self.next_id.saturating_add(1);
            let id = self.next_id;
            self.nodes.insert(id, Concept { id, label, kind, prototype: vector, observations: 1, activation: 1.0, last_seen: tick });
            id
        }

        pub fn associate(&mut self, a: u64, b: u64, amount: f32) {
            if a == b || !self.nodes.contains_key(&a) || !self.nodes.contains_key(&b) { return; }
            let key = if a < b { (a, b) } else { (b, a) };
            let amount = amount.clamp(0.0, 1.0);
            let strength = self.edges.entry(key).or_insert(0.0);
            *strength = (*strength + amount * (1.0 - *strength)).clamp(0.0, 1.0);
        }

        pub fn spread(&self, seed: u64, depth: usize) -> BTreeMap<u64, f32> {
            let mut activation = BTreeMap::new();
            if !self.nodes.contains_key(&seed) { return activation; }
            activation.insert(seed, 1.0_f32);
            let mut frontier = vec![seed];
            for _ in 0..depth {
                let mut next = Vec::new();
                for current in frontier {
                    let current_value = activation.get(&current).copied().unwrap_or(0.0);
                    for ((a, b), strength) in &self.edges {
                        let neighbor = if *a == current { Some(*b) } else if *b == current { Some(*a) } else { None };
                        if let Some(neighbor) = neighbor {
                            let candidate = current_value * *strength * 0.85;
                            let entry = activation.entry(neighbor).or_insert(0.0);
                            if candidate > *entry + 1.0e-5 { *entry = candidate; next.push(neighbor); }
                        }
                    }
                }
                frontier = next;
                if frontier.is_empty() { break; }
            }
            activation
        }

        pub fn decay(&mut self, factor: f32) {
            for node in self.nodes.values_mut() { node.activation *= factor; }
        }
    }

    pub(crate) fn feature_key(text: &str) -> u64 {
        let mut hash = 0xcbf29ce484222325_u64;
        for byte in text.as_bytes() { hash ^= *byte as u64; hash = hash.wrapping_mul(0x100000001b3); }
        hash
    }

    pub(crate) fn word_vector(word: &str) -> SparseVector {
        let mut vector = SparseVector::default();
        let chars: Vec<char> = word.chars().collect();
        if chars.is_empty() { return vector; }
        vector.add(feature_key(&format!("word-bias:{word}")), 1.0);
        for width in 2..=3 {
            for window in chars.windows(width) {
                let gram: String = window.iter().collect();
                vector.add(feature_key(&format!("char:{gram}")), 1.0 / width as f32);
            }
        }
        vector.normalize();
        vector
    }

    pub(crate) fn observation_vector(observation: &types::Observation) -> SparseVector {
        let mut vector = SparseVector::default();
        vector.add(feature_key(&format!("sense:{}", observation.sense_id)), 0.25);
        for feature in &observation.features {
            match &feature.value {
                types::FeatureValue::Number(value) => {
                    if value.is_finite() { vector.add(feature_key(&format!("number:{}", feature.name)), *value); }
                }
                types::FeatureValue::Flag(value) => vector.add(feature_key(&format!("flag:{}", feature.name)), if *value { 1.0 } else { -1.0 }),
                types::FeatureValue::Text(text) => {
                    for word in tokenize(text) { vector.add(feature_key(&format!("text:{}", word)), 1.0); }
                }
                types::FeatureValue::EntityRef(target) => {
                    vector.add(feature_key(&format!("relation:{}", feature.name)), 0.5);
                    vector.add(feature_key(&format!("relation-target:{}", target)), 0.5);
                }
            }
            vector.add(feature_key(&format!("feature:{}", feature.name)), 0.25);
        }
        vector.normalize();
        vector
    }

    pub(crate) fn tokenize(text: &str) -> Vec<String> {
        let mut words = Vec::new();
        let mut current = String::new();
        for ch in text.chars() {
            if ch.is_alphanumeric() || ch == '\'' || ch == '’' {
                for lower in ch.to_lowercase() { current.push(lower); }
            } else if !current.is_empty() { words.push(std::mem::take(&mut current)); }
        }
        if !current.is_empty() { words.push(current); }
        words
    }
}

pub mod memory {
    use super::*;

    #[derive(Clone, Debug, Default)]
    pub(crate) struct LanguageMemory {
        pub lexicon: BTreeMap<String, u64>,
        pub frequencies: BTreeMap<String, u64>,
    }

    impl LanguageMemory {
        pub fn observe(&mut self, text: &str, tick: u64, network: &mut substrate::ConceptNetwork) -> Vec<u64> {
            let words = substrate::tokenize(text);
            let mut ids = Vec::with_capacity(words.len());
            for word in &words {
                let id = if let Some(id) = self.lexicon.get(word) { *id }
                else {
                    let id = network.exact_node(format!("word:{word}"), substrate::NodeKind::Word, substrate::word_vector(word), tick);
                    self.lexicon.insert(word.clone(), id);
                    id
                };
                *self.frequencies.entry(word.clone()).or_insert(0) += 1;
                ids.push(id);
            }
            for index in 0..ids.len() {
                let end = (index + ASSOCIATION_WINDOW + 1).min(ids.len());
                for other in index + 1..end { network.associate(ids[index], ids[other], 0.12 / (other - index) as f32); }
            }
            ids
        }

        pub fn related_words(&self, word: &str, network: &substrate::ConceptNetwork, limit: usize) -> Vec<(String, f32)> {
            let Some(id) = self.lexicon.get(&word.to_lowercase()) else { return Vec::new(); };
            let activations = network.spread(*id, 1);
            let mut candidates: Vec<_> = self.lexicon.iter().filter_map(|(candidate, candidate_id)| {
                if candidate_id == id { None } else { activations.get(candidate_id).map(|value| (candidate.clone(), *value)) }
            }).collect();
            candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            candidates.truncate(limit);
            candidates
        }
    }

    #[derive(Clone, Debug, Default)]
    pub(crate) struct DriveSystem { pub values: BTreeMap<String, f32> }

    impl DriveSystem {
        pub fn new() -> Self {
            let mut values = BTreeMap::new();
            values.insert("hunger".into(), 0.2);
            values.insert("thirst".into(), 0.2);
            values.insert("fatigue".into(), 0.1);
            values.insert("safety".into(), 0.15);
            values.insert("curiosity".into(), 0.5);
            values.insert("affiliation".into(), 0.3);
            values.insert("pain".into(), 0.0);
            Self { values }
        }

        pub fn update(&mut self, observations: &[types::Observation], delta_time: f32) {
            let elapsed = if delta_time.is_finite() { delta_time.max(0.0) } else { 0.0 };
            if let Some(fatigue) = self.values.get_mut("fatigue") { *fatigue = (*fatigue + elapsed * 0.0001).clamp(0.0, 1.0); }
            for observation in observations {
                for feature in &observation.features {
                    if let Some(name) = feature.name.strip_prefix("drive.") {
                        if let types::FeatureValue::Number(value) = &feature.value {
                            if value.is_finite() { self.values.insert(name.to_string(), (*value).clamp(0.0, 1.0)); }
                        }
                    }
                }
            }
        }

        pub fn get(&self, name: &str) -> f32 { self.values.get(name).copied().unwrap_or(0.0).clamp(0.0, 1.0) }

        pub fn reward_change(before: &BTreeMap<String, f32>, after: &Self) -> f32 {
            let mut reward = 0.0;
            for (name, old) in before { reward += *old - after.get(name); }
            reward
        }
    }
}

pub mod neural {
    use super::*;

    #[derive(Clone, Debug)]
    pub(crate) struct Neuron { pub weights: Vec<f32>, pub bias: f32 }

    /// A compact trainable neural predictor with an expandable input space and
    /// hidden population. It is one learned faculty, not the entire mind.
    #[derive(Clone, Debug)]
    pub struct AdaptiveNetwork {
        pub(crate) input_keys: Vec<u64>,
        pub(crate) input_index: BTreeMap<u64, usize>,
        pub(crate) hidden: Vec<Neuron>,
        pub(crate) output_weights: Vec<f32>,
        pub(crate) output_bias: f32,
        pub(crate) samples: u64,
        pub(crate) error_average: f32,
        pub(crate) best_error: f32,
        pub(crate) plateau: u32,
        pub(crate) growth_events: u64,
    }

    impl Default for AdaptiveNetwork {
        fn default() -> Self {
            let hidden_count = 8;
            Self {
                input_keys: Vec::new(),
                input_index: BTreeMap::new(),
                hidden: (0..hidden_count).map(|_| Neuron { weights: Vec::new(), bias: 0.0 }).collect(),
                output_weights: (0..hidden_count).map(|i| if i % 2 == 0 { 0.025 } else { -0.025 }).collect(),
                output_bias: 0.0,
                samples: 0,
                error_average: 0.0,
                best_error: f32::MAX,
                plateau: 0,
                growth_events: 0,
            }
        }
    }

    impl AdaptiveNetwork {
        fn initial_weight(key: u64, unit: usize, dimension: usize) -> f32 {
            let mixed = key.rotate_left((unit % 63) as u32)
                ^ (unit as u64).wrapping_mul(0x9e3779b97f4a7c15)
                ^ (dimension as u64).wrapping_mul(0xbf58476d1ce4e5b9);
            let centered = (mixed % 2001) as f32 / 1000.0 - 1.0;
            centered / ((dimension as f32 + 1.0).sqrt())
        }

        pub(crate) fn ensure_input(&mut self, input: &substrate::SparseVector) {
            for key in input.values.keys().copied() {
                if self.input_index.contains_key(&key) { continue; }
                let dimension = self.input_keys.len();
                self.input_index.insert(key, dimension);
                self.input_keys.push(key);
                for (unit_id, neuron) in self.hidden.iter_mut().enumerate() {
                    neuron.weights.push(Self::initial_weight(key, unit_id, dimension));
                }
            }
        }

        fn dense_input(&self, input: &substrate::SparseVector) -> Vec<f32> {
            let mut dense = vec![0.0; self.input_keys.len()];
            for (key, value) in &input.values {
                if let Some(index) = self.input_index.get(key) { dense[*index] = *value; }
            }
            dense
        }

        fn forward_dense(&self, dense: &[f32]) -> (Vec<f32>, f32) {
            let activations: Vec<f32> = self.hidden.iter().map(|neuron| {
                let sum = neuron.bias + neuron.weights.iter().zip(dense).map(|(w, x)| w * x).sum::<f32>();
                sum.tanh()
            }).collect();
            let output = (self.output_bias + self.output_weights.iter().zip(&activations)
                .map(|(weight, activation)| weight * activation).sum::<f32>()).tanh();
            (activations, output)
        }

        pub(crate) fn predict(&self, input: &substrate::SparseVector) -> f32 {
            let dense = self.dense_input(input);
            self.forward_dense(&dense).1
        }

        /// One online back-propagation update. Persistent learning rules and
        /// the input representation can evolve without a fixed input ceiling.
        pub(crate) fn train(&mut self, input: &substrate::SparseVector, target: f32, meta: &learning::MetaLearner) -> f32 {
            self.ensure_input(input);
            let dense = self.dense_input(input);
            let (activations, prediction) = self.forward_dense(&dense);
            let target = if target.is_finite() { target.clamp(-1.0, 1.0) } else { 0.0 };
            let error = target - prediction;
            let output_delta = error * (1.0 - prediction * prediction);
            let previous_output_weights = self.output_weights.clone();

            for unit_id in 0..self.hidden.len() {
                let activation = activations[unit_id];
                let hidden_delta = output_delta * previous_output_weights[unit_id] * (1.0 - activation * activation);
                for (weight, value) in self.hidden[unit_id].weights.iter_mut().zip(&dense) {
                    let gradient = hidden_delta * *value;
                    *weight += meta.plastic_step(gradient as f64) as f32;
                }
                self.hidden[unit_id].bias += meta.plastic_step(hidden_delta as f64) as f32;
                self.output_weights[unit_id] += meta.plastic_step((output_delta * activation) as f64) as f32;
            }
            self.output_bias += meta.plastic_step(output_delta as f64) as f32;

            let absolute_error = error.abs();
            self.samples = self.samples.saturating_add(1);
            self.error_average = if self.samples == 1 { absolute_error } else {
                self.error_average * 0.9 + absolute_error * 0.1
            };
            if absolute_error + 1.0e-4 < self.best_error {
                self.best_error = absolute_error;
                self.plateau = 0;
            } else {
                self.plateau = self.plateau.saturating_add(1);
            }
            if self.samples >= 32 && self.plateau >= 32 {
                self.grow_hidden();
                self.plateau = 0;
                self.best_error = absolute_error;
            }
            absolute_error
        }

        /// Structural plasticity: add a unit when persistent error plateaus.
        /// There is deliberately no configured maximum hidden-unit count.
        fn grow_hidden(&mut self) {
            let unit_id = self.hidden.len();
            let weights = self.input_keys.iter().enumerate()
                .map(|(dimension, key)| Self::initial_weight(*key, unit_id, dimension))
                .collect();
            self.hidden.push(Neuron { weights, bias: 0.0 });
            self.output_weights.push(if unit_id % 2 == 0 { 0.01 } else { -0.01 });
            self.growth_events = self.growth_events.saturating_add(1);
        }

        pub fn input_dimensions(&self) -> usize { self.input_keys.len() }
        pub fn hidden_units(&self) -> usize { self.hidden.len() }
        pub fn parameter_count(&self) -> usize {
            self.hidden.iter().map(|unit| unit.weights.len() + 1).sum::<usize>()
                + self.output_weights.len() + 1
        }
        pub fn growth_events(&self) -> u64 { self.growth_events }
    }
}

pub mod semantic {
    use super::*;

    /// Stable internal identity for one entity in this mind's world model.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct EntityId(pub u64);

    #[derive(Clone, Debug, PartialEq)]
    pub struct EntitySummary {
        pub id: EntityId,
        pub key: String,
        /// Bounds of all mentions, including relation references.
        pub first_mentioned_tick: u64,
        pub last_mentioned_tick: u64,
        /// Bounds of direct sensory observations; None for unresolved placeholders.
        pub first_observed_tick: Option<u64>,
        pub last_observed_tick: Option<u64>,
        pub observation_count: u64,
        pub reference_count: u64,
        pub first_evidence_sequence: u64,
        pub last_evidence_sequence: u64,
        pub is_placeholder: bool,
    }

    /// A typed, evidence-backed property. Distinct values remain separate facts.
    #[derive(Clone, Debug, PartialEq)]
    pub struct AttributeFact {
        pub subject: EntityId,
        pub subject_key: String,
        pub name: String,
        pub value: types::FeatureValue,
        pub first_seen_tick: u64,
        pub last_seen_tick: u64,
        pub observations: u64,
        pub first_evidence_sequence: u64,
        pub last_evidence_sequence: u64,
    }

    /// A directed semantic edge: subject --predicate--> object.
    #[derive(Clone, Debug, PartialEq)]
    pub struct RelationFact {
        pub subject: EntityId,
        pub subject_key: String,
        pub predicate: String,
        pub object: EntityId,
        pub object_key: String,
        pub first_seen_tick: u64,
        pub last_seen_tick: u64,
        pub observations: u64,
        pub first_evidence_sequence: u64,
        pub last_evidence_sequence: u64,
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq)]
    pub struct SemanticMemoryStats {
        pub entities: usize,
        pub observed_entities: usize,
        pub placeholders: usize,
        pub attribute_facts: usize,
        pub relation_facts: usize,
        pub attribute_evidence: u64,
        pub relation_evidence: u64,
    }

    #[derive(Clone, Debug)]
    struct EntityNode {
        summary: EntitySummary,
    }

    #[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
    enum ValueKey {
        Number(u32),
        Flag(bool),
        Text(String),
    }

    impl ValueKey {
        fn from_value(value: &types::FeatureValue) -> Option<Self> {
            match value {
                types::FeatureValue::Number(number) if number.is_finite() => Some(Self::Number(number.to_bits())),
                types::FeatureValue::Number(_) => None,
                types::FeatureValue::Flag(flag) => Some(Self::Flag(*flag)),
                types::FeatureValue::Text(text) => Some(Self::Text(text.clone())),
                types::FeatureValue::EntityRef(_) => None,
            }
        }
    }

    /// Rebuildable semantic indexes over immutable hippocampal observations.
    /// The journal remains the durable source of truth.
    #[derive(Clone, Debug, Default)]
    pub(crate) struct SemanticMemory {
        next_entity_id: u64,
        entity_ids: BTreeMap<String, EntityId>,
        entities: BTreeMap<EntityId, EntityNode>,
        attributes: BTreeMap<(EntityId, String, ValueKey), AttributeFact>,
        attributes_by_subject: BTreeMap<EntityId, Vec<(String, ValueKey)>>,
        attributes_by_name: BTreeMap<String, Vec<(EntityId, ValueKey)>>,
        relations: BTreeMap<(EntityId, String, EntityId), RelationFact>,
        relations_by_subject: BTreeMap<EntityId, Vec<(String, EntityId)>>,
        relations_by_object: BTreeMap<EntityId, Vec<(EntityId, String)>>,
        relations_by_predicate: BTreeMap<String, Vec<(EntityId, EntityId)>>,
    }

    impl SemanticMemory {
        fn touch_entity(&mut self, key: &str, tick: u64, sequence: u64, observed: bool) -> Option<EntityId> {
            if key.is_empty() { return None; }
            let id = if let Some(id) = self.entity_ids.get(key) {
                *id
            } else {
                self.next_entity_id = self.next_entity_id.saturating_add(1);
                let id = EntityId(self.next_entity_id);
                self.entity_ids.insert(key.to_string(), id);
                self.entities.insert(id, EntityNode {
                    summary: EntitySummary {
                        id, key: key.to_string(),
                        first_mentioned_tick: tick, last_mentioned_tick: tick,
                        first_observed_tick: None, last_observed_tick: None,
                        observation_count: 0, reference_count: 0,
                        first_evidence_sequence: sequence, last_evidence_sequence: sequence,
                        is_placeholder: true,
                    },
                });
                id
            };

            let node = self.entities.get_mut(&id)?;
            let summary = &mut node.summary;
            summary.first_mentioned_tick = summary.first_mentioned_tick.min(tick);
            summary.last_mentioned_tick = summary.last_mentioned_tick.max(tick);
            summary.first_evidence_sequence = summary.first_evidence_sequence.min(sequence);
            summary.last_evidence_sequence = summary.last_evidence_sequence.max(sequence);
            if observed {
                summary.first_observed_tick = Some(summary.first_observed_tick.map(|value| value.min(tick)).unwrap_or(tick));
                summary.last_observed_tick = Some(summary.last_observed_tick.map(|value| value.max(tick)).unwrap_or(tick));
                summary.observation_count = summary.observation_count.saturating_add(1);
                summary.is_placeholder = false;
            } else {
                summary.reference_count = summary.reference_count.saturating_add(1);
            }
            Some(id)
        }

        pub(crate) fn observe(&mut self, observation: &types::Observation, sequence: u64) {
            let Some(subject) = self.touch_entity(&observation.subject, observation.tick, sequence, true) else {
                return;
            };
            let subject_key = observation.subject.clone();

            for feature in &observation.features {
                match &feature.value {
                    types::FeatureValue::EntityRef(target_key) => {
                        let Some(object) = self.touch_entity(target_key, observation.tick, sequence, false) else {
                            continue;
                        };
                        let key = (subject, feature.name.clone(), object);
                        if !self.relations.contains_key(&key) {
                            self.relations_by_subject.entry(subject).or_default().push((feature.name.clone(), object));
                            self.relations_by_object.entry(object).or_default().push((subject, feature.name.clone()));
                            self.relations_by_predicate.entry(feature.name.clone()).or_default().push((subject, object));
                        }
                        let fact = self.relations.entry(key).or_insert_with(|| RelationFact {
                            subject, subject_key: subject_key.clone(), predicate: feature.name.clone(),
                            object, object_key: target_key.clone(),
                            first_seen_tick: observation.tick, last_seen_tick: observation.tick,
                            observations: 0, first_evidence_sequence: sequence, last_evidence_sequence: sequence,
                        });
                        fact.first_seen_tick = fact.first_seen_tick.min(observation.tick);
                        fact.last_seen_tick = fact.last_seen_tick.max(observation.tick);
                        fact.observations = fact.observations.saturating_add(1);
                        fact.first_evidence_sequence = fact.first_evidence_sequence.min(sequence);
                        fact.last_evidence_sequence = fact.last_evidence_sequence.max(sequence);
                    }
                    value => {
                        let Some(value_key) = ValueKey::from_value(value) else { continue; };
                        let key = (subject, feature.name.clone(), value_key.clone());
                        if !self.attributes.contains_key(&key) {
                            self.attributes_by_subject.entry(subject).or_default().push((feature.name.clone(), value_key.clone()));
                            self.attributes_by_name.entry(feature.name.clone()).or_default().push((subject, value_key));
                        }
                        let fact = self.attributes.entry(key).or_insert_with(|| AttributeFact {
                            subject, subject_key: subject_key.clone(), name: feature.name.clone(),
                            value: value.clone(),
                            first_seen_tick: observation.tick, last_seen_tick: observation.tick,
                            observations: 0, first_evidence_sequence: sequence, last_evidence_sequence: sequence,
                        });
                        fact.first_seen_tick = fact.first_seen_tick.min(observation.tick);
                        fact.last_seen_tick = fact.last_seen_tick.max(observation.tick);
                        fact.observations = fact.observations.saturating_add(1);
                        fact.first_evidence_sequence = fact.first_evidence_sequence.min(sequence);
                        fact.last_evidence_sequence = fact.last_evidence_sequence.max(sequence);
                    }
                }
            }
        }

        pub fn entity(&self, key: &str) -> Option<EntitySummary> {
            let id = self.entity_ids.get(key)?;
            self.entities.get(id).map(|node| node.summary.clone())
        }

        pub fn attributes_of(&self, key: &str) -> Vec<AttributeFact> {
            let Some(id) = self.entity_ids.get(key) else { return Vec::new(); };
            self.attributes_by_subject.get(id).into_iter().flatten()
                .filter_map(|(name, value)| self.attributes.get(&(*id, name.clone(), value.clone())).cloned())
                .collect()
        }

        pub fn entities_with_attribute(&self, name: &str, value: &types::FeatureValue) -> Vec<EntitySummary> {
            let Some(value_key) = ValueKey::from_value(value) else { return Vec::new(); };
            self.attributes_by_name.get(name).into_iter().flatten()
                .filter_map(|(id, indexed_value)| {
                    if *indexed_value != value_key { return None; }
                    self.entities.get(id).map(|node| node.summary.clone())
                })
                .collect()
        }

        pub fn relations_from(&self, key: &str) -> Vec<RelationFact> {
            let Some(id) = self.entity_ids.get(key) else { return Vec::new(); };
            self.relations_by_subject.get(id).into_iter().flatten()
                .filter_map(|(predicate, object)| self.relations.get(&(*id, predicate.clone(), *object)).cloned())
                .collect()
        }

        pub fn relations_to(&self, key: &str) -> Vec<RelationFact> {
            let Some(id) = self.entity_ids.get(key) else { return Vec::new(); };
            self.relations_by_object.get(id).into_iter().flatten()
                .filter_map(|(subject, predicate)| self.relations.get(&(*subject, predicate.clone(), *id)).cloned())
                .collect()
        }

        pub fn relations_with_predicate(&self, predicate: &str) -> Vec<RelationFact> {
            self.relations_by_predicate.get(predicate).into_iter().flatten()
                .filter_map(|(subject, object)| self.relations.get(&(*subject, predicate.to_string(), *object)).cloned())
                .collect()
        }

        pub fn stats(&self) -> SemanticMemoryStats {
            SemanticMemoryStats {
                entities: self.entities.len(),
                observed_entities: self.entities.values().filter(|node| !node.summary.is_placeholder).count(),
                placeholders: self.entities.values().filter(|node| node.summary.is_placeholder).count(),
                attribute_facts: self.attributes.len(),
                relation_facts: self.relations.len(),
                attribute_evidence: self.attributes.values().map(|fact| fact.observations).sum(),
                relation_evidence: self.relations.values().map(|fact| fact.observations).sum(),
            }
        }
    }
}

pub mod world_model {
    use super::*;

    #[derive(Clone, Debug, Default)]
    pub(crate) struct TransitionModel {
        pub mean_delta: substrate::SparseVector,
        pub samples: u64,
        pub error_average: f32,
    }

    impl TransitionModel {
        pub fn predict(&self) -> substrate::SparseVector { self.mean_delta.clone() }
        pub fn learn(&mut self, actual_delta: &substrate::SparseVector, meta: &learning::MetaLearner) -> f32 {
            let error = self.mean_delta.mean_error(actual_delta);
            self.mean_delta.move_toward(actual_delta, meta);
            self.samples = self.samples.saturating_add(1);
            self.error_average = if self.samples == 1 { error } else { self.error_average * 0.9 + error * 0.1 };
            error
        }
    }

    #[derive(Clone, Debug)]
    pub(crate) struct PendingExperience {
        pub action_id: String,
        pub state_concept: u64,
        pub before: substrate::SparseVector,
        pub predicted_delta: substrate::SparseVector,
        pub drives_before: BTreeMap<String, f32>,
        pub neural_input: substrate::SparseVector,
    }
}

#[derive(Clone, Debug, Default)]
struct CognitiveState {
    generation: u64,
    tick: u64,
    experiences: u64,
    concepts: substrate::ConceptNetwork,
    language: memory::LanguageMemory,
    drives: memory::DriveSystem,
    meta: learning::MetaLearner,
    neural: neural::AdaptiveNetwork,
    structural: learning::StructuralPlasticity,
    q_values: BTreeMap<(u64, String), f32>,
    action_counts: BTreeMap<String, u64>,
    transitions: BTreeMap<String, world_model::TransitionModel>,
    last_prediction_error: Option<f32>,
}

#[derive(Clone, Debug)]
struct JournalEntry {
    sequence: u64,
    offset: u64,
    payload_len: u64,
    frame_len: u64,
    tick: u64,
}

#[derive(Clone, Debug, Default)]
struct JournalIndex {
    entries: Vec<JournalEntry>,
    byte_len: u64,
    recovered_tail_bytes: u64,
}

pub struct Mind {
    directory: PathBuf,
    senses: BTreeMap<String, types::SenseDescriptor>,
    body: BTreeMap<String, types::ActionAffordance>,
    state: CognitiveState,
    journal: JournalIndex,
    semantic: semantic::SemanticMemory,
    pending: Option<world_model::PendingExperience>,
}

impl Mind {
    /// Open or initialize one entity's persistent brain.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let directory = path.as_ref().to_path_buf();
        create_anatomy(&directory)?;
        let mut state = load_best_state(&directory)?.unwrap_or_else(|| {
            let mut state = CognitiveState::default();
            state.drives = memory::DriveSystem::new();
            state
        });
        let (journal, semantic) = scan_journal(&directory.join("hippocampus/episodes/experience.journal"))?;
        // The append-only journal is the source of truth for recorded observations.
        // Reconcile a snapshot that may have been interrupted after journal sync.
        state.experiences = state.experiences.max(journal.entries.len() as u64);
        Ok(Self { directory, senses: BTreeMap::new(), body: BTreeMap::new(), state, journal, semantic, pending: None })
    }

    pub fn register_sense(&mut self, descriptor: types::SenseDescriptor) {
        self.senses.insert(descriptor.id.clone(), descriptor);
    }

    pub fn register_action(&mut self, affordance: types::ActionAffordance) {
        self.body.insert(affordance.id.clone(), affordance);
    }

    pub fn replace_body(&mut self, affordances: impl IntoIterator<Item = types::ActionAffordance>) {
        self.body.clear();
        for affordance in affordances { self.register_action(affordance); }
    }

    /// Advance one simulation step. Observations are captured automatically.
    /// The host normally executes the first ranked intent and supplies its
    /// consequence in the next tick.
    pub fn tick(&mut self, observations: &[types::Observation], delta_time: f32) -> io::Result<types::MindOutput> {
        for observation in observations {
            if !self.senses.contains_key(&observation.sense_id) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("unregistered sense: {}", observation.sense_id)));
            }
        }

        self.state.tick = self.state.tick.saturating_add(1);
        self.state.drives.update(observations, delta_time);
        self.state.concepts.decay(0.92);

        let mut combined = substrate::SparseVector::default();
        let mut activated = Vec::new();
        let mut journal_events = Vec::new();
        for observation in observations {
            let vector = substrate::observation_vector(observation);
            for (key, value) in &vector.values { combined.add(*key, *value); }
            if let Some(id) = self.state.concepts.observe(vector, self.state.tick, &self.state.meta) { activated.push(id); }
            for feature in &observation.features {
                if let types::FeatureValue::Text(text) = &feature.value {
                    let word_ids = self.state.language.observe(text, self.state.tick, &mut self.state.concepts);
                    if let Some(percept_id) = activated.last().copied() {
                        for word_id in word_ids { self.state.concepts.associate(percept_id, word_id, 0.08); }
                    }
                }
            }
            journal_events.push((observation.tick, observation.clone(), encode_observation(observation)));
        }
        combined.normalize();

        let focus = activated.last().copied();
        let mut prediction_error = None;
        if let (Some(pending), Some(_focus)) = (self.pending.take(), focus) {
            let actual_delta = substrate::SparseVector::delta(&combined, &pending.before);
            let model = self.state.transitions.entry(pending.action_id.clone()).or_default();
            let error = pending.predicted_delta.mean_error(&actual_delta);
            model.learn(&actual_delta, &self.state.meta);
            self.state.meta.observe_error(error as f64);
            self.state.last_prediction_error = Some(error);
            prediction_error = Some(error);

            let reward = memory::DriveSystem::reward_change(&pending.drives_before, &self.state.drives);
            let neural_error = self.state.neural.train(&pending.neural_input, reward.clamp(-1.0, 1.0), &self.state.meta);
            self.state.meta.observe_error(neural_error as f64);
            let key = (pending.state_concept, pending.action_id.clone());
            let current = self.state.q_values.get(&key).copied().unwrap_or(0.0) as f64;
            let step = self.state.meta.plastic_step(reward as f64 - current);
            self.state.q_values.insert(key, (current + step) as f32);

            if self.state.meta.growth_pressure(error as f64, 0.65) {
                self.state.structural.record_growth(self.state.tick);
                let mut pressure = substrate::SparseVector::default();
                pressure.add(substrate::feature_key(&format!("prediction-error:{}", pending.action_id)), error);
                self.state.concepts.exact_node(
                    format!("learning-pressure:{}", self.state.tick),
                    substrate::NodeKind::Meta, pressure, self.state.tick,
                );
            }
        } else {
            self.pending = None;
        }

        for (event_tick, observation, payload) in journal_events {
            let sequence = (self.journal.entries.len() as u64).saturating_add(1);
            let entry = append_event(&self.directory, &payload, event_tick, sequence)?;
            self.journal.byte_len = entry.offset.saturating_add(entry.frame_len);
            self.journal.entries.push(entry);
            self.semantic.observe(&observation, sequence);
            self.state.experiences = self.state.experiences.saturating_add(1);
        }

        let intents = self.rank_actions(focus, &combined);
        if let (Some(first), Some(state_concept)) = (intents.first(), focus) {
            let model = self.state.transitions.get(&first.action_id).cloned().unwrap_or_default();
            let drives_before = self.state.drives.values.clone();
            let mut neural_input = combined.clone();
            neural_input.add(substrate::feature_key(&format!("body-action:{}", first.action_id)), 1.0);
            neural_input.normalize();
            self.state.neural.ensure_input(&neural_input);
            self.pending = Some(world_model::PendingExperience {
                action_id: first.action_id.clone(), state_concept, before: combined,
                predicted_delta: model.predict(), drives_before, neural_input,
            });
            *self.state.action_counts.entry(first.action_id.clone()).or_insert(0) += 1;
        }
        self.save()?;

        let intents = intents.into_iter().take(DEFAULT_TOP_ACTIONS).collect();
        Ok(types::MindOutput { intents, focus_concept: focus, prediction_error, concepts_activated: activated.len() })
    }

    /// Cancel the pending prediction if the host did not execute the first intent.
    pub fn cancel_pending_action(&mut self) { self.pending = None; }

    fn rank_actions(&mut self, focus: Option<u64>, state: &substrate::SparseVector) -> Vec<types::ActionIntent> {
        let mut intents = Vec::with_capacity(self.body.len());
        for action in self.body.values() {
            let state_id = focus.unwrap_or(0);
            let learned = self.state.q_values.get(&(state_id, action.id.clone())).copied().unwrap_or(0.0);
            let novelty = 1.0 / (1.0 + self.state.action_counts.get(&action.id).copied().unwrap_or(0) as f32);
            let drive_value = action.drive_effects.iter().map(|(drive, effect)| self.state.drives.get(drive) * *effect).sum::<f32>();
            let curiosity = self.state.drives.get("curiosity");
            let mut neural_input = state.clone();
            neural_input.add(substrate::feature_key(&format!("body-action:{}", action.id)), 1.0);
            neural_input.normalize();
            self.state.neural.ensure_input(&neural_input);
            let neural_value = self.state.neural.predict(&neural_input);
            let score = learned + neural_value + drive_value + curiosity * novelty
                - action.effort.max(0.0) * 0.05 - action.risk.max(0.0) * 0.2;
            intents.push(types::ActionIntent { action_id: action.id.clone(), score, predicted_novelty: novelty, learned_value: learned, neural_value });
        }
        intents.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.action_id.cmp(&b.action_id)));
        intents
    }

    pub fn save(&mut self) -> io::Result<()> {
        self.state.generation = self.state.generation.saturating_add(1);
        let bytes = encode_state(&self.state);
        let slot = if self.state.generation % 2 == 0 { "state-a.bin" } else { "state-b.bin" };
        let target = self.directory.join("brainstem").join(slot);
        let temp = target.with_extension("tmp");
        {
            let mut file = File::create(&temp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        if target.exists() { fs::remove_file(&target)?; }
        fs::rename(&temp, &target)?;
        Ok(())
    }

    pub fn stats(&self) -> types::MindStats {
        types::MindStats {
            ticks: self.state.tick,
            concepts: self.state.concepts.nodes.len(),
            entities: self.semantic.stats().entities,
            attributes: self.semantic.stats().attribute_facts,
            relations: self.semantic.stats().relation_facts,
            associations: self.state.concepts.edges.len(),
            known_words: self.state.language.lexicon.len(),
            experiences_recorded: self.state.experiences,
            journal_events: self.journal.entries.len() as u64,
            journal_bytes: self.journal.byte_len,
            journal_recovered_tail_bytes: self.journal.recovered_tail_bytes,
            prediction_error: self.state.last_prediction_error,
            adaptive_learning_rate: self.state.meta.learning_rate(),
            structural_growth_events: self.state.structural.growth_events,
            neural_units: self.state.neural.hidden_units(),
            neural_parameters: self.state.neural.parameter_count(),
            neural_growth_events: self.state.neural.growth_events(),
        }
    }

    /// Return the newest requested episodes in original append order.
    /// A zero limit returns an empty result without opening the journal.
    pub fn recall_recent(&self, limit: usize) -> io::Result<Vec<types::EpisodicRecord>> {
        let count = limit.min(self.journal.entries.len());
        if count == 0 { return Ok(Vec::new()); }
        let start = self.journal.entries.len() - count;
        let mut file = File::open(self.directory.join("hippocampus/episodes/experience.journal"))?;
        let mut records = Vec::with_capacity(count);
        for entry in &self.journal.entries[start..] {
            records.push(types::EpisodicRecord {
                sequence: entry.sequence,
                observation: read_event_at(&mut file, entry)?,
            });
        }
        Ok(records)
    }

    /// Retrieve one exact durable event by its 1-based append sequence.
    pub fn recall_event(&self, sequence: u64) -> io::Result<Option<types::EpisodicRecord>> {
        let Some(index) = sequence.checked_sub(1).and_then(|value| usize::try_from(value).ok()) else {
            return Ok(None);
        };
        let Some(entry) = self.journal.entries.get(index) else { return Ok(None); };
        let mut file = File::open(self.directory.join("hippocampus/episodes/experience.journal"))?;
        Ok(Some(types::EpisodicRecord {
            sequence: entry.sequence,
            observation: read_event_at(&mut file, entry)?,
        }))
    }

    /// Semantic entity lookup reconstructed from the observation journal.
    pub fn entity(&self, key: &str) -> Option<semantic::EntitySummary> {
        self.semantic.entity(key)
    }

    pub fn attributes_of(&self, key: &str) -> Vec<semantic::AttributeFact> {
        self.semantic.attributes_of(key)
    }

    pub fn entities_with_attribute(&self, name: &str, value: &types::FeatureValue) -> Vec<semantic::EntitySummary> {
        self.semantic.entities_with_attribute(name, value)
    }

    pub fn relations_with_predicate(&self, predicate: &str) -> Vec<semantic::RelationFact> {
        self.semantic.relations_with_predicate(predicate)
    }

    pub fn relations_from(&self, key: &str) -> Vec<semantic::RelationFact> {
        self.semantic.relations_from(key)
    }

    pub fn relations_to(&self, key: &str) -> Vec<semantic::RelationFact> {
        self.semantic.relations_to(key)
    }

    pub fn semantic_memory_stats(&self) -> semantic::SemanticMemoryStats {
        self.semantic.stats()
    }

    /// Summary of the validated journal index rebuilt when this mind was opened.
    pub fn episodic_memory_stats(&self) -> types::EpisodicMemoryStats {
        types::EpisodicMemoryStats {
            event_count: self.journal.entries.len() as u64,
            byte_len: self.journal.byte_len,
            first_tick: self.journal.entries.first().map(|entry| entry.tick),
            last_tick: self.journal.entries.last().map(|entry| entry.tick),
            recovered_tail_bytes: self.journal.recovered_tail_bytes,
        }
    }

    pub fn related_words(&self, word: &str, limit: usize) -> Vec<(String, f32)> {
        self.state.language.related_words(word, &self.state.concepts, limit)
    }
    pub fn directory(&self) -> &Path { &self.directory }
}

fn create_anatomy(root: &Path) -> io::Result<()> {
    for region in [
        "brainstem", "thalamus", "reticular-formation", "hypothalamus", "amygdala",
        "hippocampus/episodes", "hippocampus/indexes", "cortex/prefrontal", "cortex/temporal",
        "cortex/parietal", "cortex/occipital", "cortex/auditory", "basal-ganglia",
        "cerebellum", "insula", "corpus-callosum", "default-mode", "archive",
    ] { fs::create_dir_all(root.join(region))?; }
    let manifest = root.join("manifest.bin");
    if !manifest.exists() {
        let mut file = File::create(manifest)?;
        file.write_all(b"411-BRAIN\nversion=1\nformat=std-only\n")?;
        file.sync_all()?;
    }
    Ok(())
}

fn append_event(root: &Path, payload: &[u8], tick: u64, sequence: u64) -> io::Result<JournalEntry> {
    if payload.len() as u64 > MAX_EVENT_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "411 episode exceeds journal record limit"));
    }
    let mut frame = Vec::with_capacity(EVENT_MAGIC.len() + 16 + payload.len());
    frame.extend_from_slice(EVENT_MAGIC);
    frame.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    frame.extend_from_slice(payload);
    frame.extend_from_slice(&checksum(payload).to_le_bytes());

    let mut file = OpenOptions::new().create(true).append(true).open(root.join("hippocampus/episodes/experience.journal"))?;
    let offset = file.metadata()?.len();
    file.write_all(&frame)?;
    // A successful tick only counts this episode after its frame is durable.
    file.sync_data()?;
    Ok(JournalEntry {
        sequence,
        offset,
        payload_len: payload.len() as u64,
        frame_len: frame.len() as u64,
        tick,
    })
}

fn scan_journal(path: &Path) -> io::Result<(JournalIndex, semantic::SemanticMemory)> {
    let mut file = match OpenOptions::new().read(true).write(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok((JournalIndex::default(), semantic::SemanticMemory::default()));
        }
        Err(error) => return Err(error),
    };
    let file_len = file.metadata()?.len();
    let mut offset = 0_u64;
    let mut entries = Vec::new();
    let mut semantic_memory = semantic::SemanticMemory::default();
    let mut recovered_tail_bytes = 0_u64;

    while offset < file_len {
        let remaining = file_len - offset;
        file.seek(SeekFrom::Start(offset))?;

        if remaining < EVENT_MAGIC.len() as u64 {
            let mut suffix = vec![0_u8; remaining as usize];
            file.read_exact(&mut suffix)?;
            if EVENT_MAGIC.starts_with(&suffix) {
                recovered_tail_bytes = remaining;
                break;
            }
            return Err(invalid_data());
        }

        let mut magic = [0_u8; 4];
        file.read_exact(&mut magic)?;
        if &magic != EVENT_MAGIC { return Err(invalid_data()); }

        // A valid magic followed by a short length is a torn trailing append.
        if remaining < (EVENT_MAGIC.len() + 8) as u64 {
            recovered_tail_bytes = remaining;
            break;
        }

        let mut length_bytes = [0_u8; 8];
        file.read_exact(&mut length_bytes)?;
        let payload_len = u64::from_le_bytes(length_bytes);
        if payload_len > MAX_EVENT_BYTES { return Err(invalid_data()); }

        let frame_len = EVENT_MAGIC.len() as u64 + 8 + payload_len + 8;
        if remaining < frame_len {
            recovered_tail_bytes = remaining;
            break;
        }

        let mut payload = vec![0_u8; payload_len as usize];
        file.read_exact(&mut payload)?;
        let mut checksum_bytes = [0_u8; 8];
        file.read_exact(&mut checksum_bytes)?;
        if checksum(&payload) != u64::from_le_bytes(checksum_bytes) {
            // A complete frame with a bad checksum is corruption, not a torn write.
            return Err(invalid_data());
        }
        let observation = decode_observation(&payload)?;
        let sequence = (entries.len() as u64).saturating_add(1);
        semantic_memory.observe(&observation, sequence);
        entries.push(JournalEntry {
            sequence,
            offset,
            payload_len,
            frame_len,
            tick: observation.tick,
        });
        offset = offset.saturating_add(frame_len);
    }

    if recovered_tail_bytes > 0 {
        file.set_len(offset)?;
        file.sync_all()?;
    }
    Ok((JournalIndex { entries, byte_len: offset, recovered_tail_bytes }, semantic_memory))
}

fn read_event_at(file: &mut File, entry: &JournalEntry) -> io::Result<types::Observation> {
    file.seek(SeekFrom::Start(entry.offset))?;
    let mut magic = [0_u8; 4];
    file.read_exact(&mut magic)?;
    if &magic != EVENT_MAGIC { return Err(invalid_data()); }

    let mut length_bytes = [0_u8; 8];
    file.read_exact(&mut length_bytes)?;
    let payload_len = u64::from_le_bytes(length_bytes);
    if payload_len != entry.payload_len || payload_len > MAX_EVENT_BYTES { return Err(invalid_data()); }

    let mut payload = vec![0_u8; payload_len as usize];
    file.read_exact(&mut payload)?;
    let mut checksum_bytes = [0_u8; 8];
    file.read_exact(&mut checksum_bytes)?;
    if checksum(&payload) != u64::from_le_bytes(checksum_bytes) { return Err(invalid_data()); }

    let observation = decode_observation(&payload)?;
    if observation.tick != entry.tick { return Err(invalid_data()); }
    Ok(observation)
}

fn encode_observation(observation: &types::Observation) -> Vec<u8> {
    let mut writer = BinWriter::default();
    writer.u64(observation.tick);
    writer.string(&observation.sense_id);
    writer.string(&observation.subject);
    writer.u32(observation.features.len() as u32);
    for feature in &observation.features {
        writer.string(&feature.name);
        match &feature.value {
            types::FeatureValue::Number(value) => { writer.u8(0); writer.f32(*value); }
            types::FeatureValue::Flag(value) => { writer.u8(1); writer.u8(u8::from(*value)); }
            types::FeatureValue::Text(value) => { writer.u8(2); writer.string(value); }
            types::FeatureValue::EntityRef(value) => { writer.u8(3); writer.string(value); }
        }
    }
    writer.bytes
}

fn decode_observation(payload: &[u8]) -> io::Result<types::Observation> {
    let mut reader = BinReader::new(payload);
    let tick = reader.u64()?;
    let sense_id = reader.string()?;
    let subject = reader.string()?;
    let feature_count = reader.count()?;
    let mut features = Vec::with_capacity(feature_count);
    for _ in 0..feature_count {
        let name = reader.string()?;
        let value = match reader.u8()? {
            0 => types::FeatureValue::Number(reader.f32()?),
            1 => match reader.u8()? {
                0 => types::FeatureValue::Flag(false),
                1 => types::FeatureValue::Flag(true),
                _ => return Err(invalid_data()),
            },
            2 => types::FeatureValue::Text(reader.string()?),
            3 => types::FeatureValue::EntityRef(reader.string()?),
            _ => return Err(invalid_data()),
        };
        features.push(types::Feature { name, value });
    }
    if !reader.finished() { return Err(invalid_data()); }
    Ok(types::Observation { tick, sense_id, subject, features })
}

#[derive(Default)]
struct BinWriter { bytes: Vec<u8> }
impl BinWriter {
    fn u8(&mut self, value: u8) { self.bytes.push(value); }
    fn u32(&mut self, value: u32) { self.bytes.extend_from_slice(&value.to_le_bytes()); }
    fn u64(&mut self, value: u64) { self.bytes.extend_from_slice(&value.to_le_bytes()); }
    fn f32(&mut self, value: f32) { self.u32(value.to_bits()); }
    fn f64(&mut self, value: f64) { self.u64(value.to_bits()); }
    fn string(&mut self, value: &str) { self.u32(value.len() as u32); self.bytes.extend_from_slice(value.as_bytes()); }
    fn sparse(&mut self, value: &substrate::SparseVector) {
        self.u32(value.values.len() as u32);
        for (key, weight) in &value.values { self.u64(*key); self.f32(*weight); }
    }
    fn string_f32_map(&mut self, value: &BTreeMap<String, f32>) {
        self.u32(value.len() as u32);
        for (key, item) in value { self.string(key); self.f32(*item); }
    }
}

struct BinReader<'a> { bytes: &'a [u8], at: usize }
impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8]) -> Self { Self { bytes, at: 0 } }
    fn take(&mut self, length: usize) -> io::Result<&'a [u8]> {
        let end = self.at.checked_add(length).ok_or_else(invalid_data)?;
        if end > self.bytes.len() { return Err(invalid_data()); }
        let result = &self.bytes[self.at..end]; self.at = end; Ok(result)
    }
    fn u8(&mut self) -> io::Result<u8> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> io::Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| invalid_data())?)) }
    fn u64(&mut self) -> io::Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| invalid_data())?)) }
    fn f32(&mut self) -> io::Result<f32> { Ok(f32::from_bits(self.u32()?)) }
    fn f64(&mut self) -> io::Result<f64> { Ok(f64::from_bits(self.u64()?)) }
    fn count(&mut self) -> io::Result<usize> {
        let count = self.u32()? as usize;
        if count > MAX_DECODE_ITEMS { Err(invalid_data()) } else { Ok(count) }
    }
    fn string(&mut self) -> io::Result<String> {
        let length = self.count()?;
        let bytes = self.take(length)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| invalid_data())
    }
    fn sparse(&mut self) -> io::Result<substrate::SparseVector> {
        let mut value = substrate::SparseVector::default();
        for _ in 0..self.count()? { let key = self.u64()?; let weight = self.f32()?; if weight.is_finite() { value.values.insert(key, weight); } }
        Ok(value)
    }
    fn string_f32_map(&mut self) -> io::Result<BTreeMap<String, f32>> {
        let mut value = BTreeMap::new();
        for _ in 0..self.count()? { let key = self.string()?; let item = self.f32()?; if item.is_finite() { value.insert(key, item); } }
        Ok(value)
    }
    fn finished(&self) -> bool { self.at == self.bytes.len() }
}

fn invalid_data() -> io::Error { io::Error::new(io::ErrorKind::InvalidData, "invalid 411 brain data") }
fn checksum(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325_u64;
    for byte in bytes { hash ^= *byte as u64; hash = hash.wrapping_mul(0x100000001b3); }
    hash
}

fn encode_state(state: &CognitiveState) -> Vec<u8> {
    let mut writer = BinWriter::default();
    writer.bytes.extend_from_slice(STATE_MAGIC);
    writer.u32(STATE_VERSION);
    writer.u64(state.generation);
    writer.u64(state.tick);
    writer.u64(state.experiences);
    writer.f64(state.meta.log_rate);
    writer.u8(u8::from(state.meta.error_average.is_some()));
    writer.f64(state.meta.error_average.unwrap_or(0.0));
    writer.u64(state.meta.improvements);
    writer.u64(state.meta.regressions);
    writer.u64(state.structural.growth_events);
    writer.u64(state.structural.last_growth_tick);
    writer.u8(u8::from(state.last_prediction_error.is_some()));
    writer.f32(state.last_prediction_error.unwrap_or(0.0));

    writer.string_f32_map(&state.drives.values);
    writer.u64(state.concepts.next_id);
    writer.u32(state.concepts.nodes.len() as u32);
    for node in state.concepts.nodes.values() {
        writer.u64(node.id); writer.string(&node.label);
        writer.u8(match node.kind { substrate::NodeKind::Percept => 0, substrate::NodeKind::Word => 1, substrate::NodeKind::Meta => 2 });
        writer.sparse(&node.prototype); writer.u64(node.observations); writer.f32(node.activation); writer.u64(node.last_seen);
    }
    writer.u32(state.concepts.edges.len() as u32);
    for ((a, b), strength) in &state.concepts.edges { writer.u64(*a); writer.u64(*b); writer.f32(*strength); }
    writer.u32(state.language.lexicon.len() as u32);
    for (word, id) in &state.language.lexicon { writer.string(word); writer.u64(*id); }
    writer.u32(state.language.frequencies.len() as u32);
    for (word, count) in &state.language.frequencies { writer.string(word); writer.u64(*count); }
    writer.u32(state.q_values.len() as u32);
    for ((concept, action), value) in &state.q_values { writer.u64(*concept); writer.string(action); writer.f32(*value); }
    writer.u32(state.action_counts.len() as u32);
    for (action, count) in &state.action_counts { writer.string(action); writer.u64(*count); }
    writer.u32(state.transitions.len() as u32);
    for (action, model) in &state.transitions { writer.string(action); writer.sparse(&model.mean_delta); writer.u64(model.samples); writer.f32(model.error_average); }
    writer.u64(state.neural.samples);
    writer.f32(state.neural.error_average);
    writer.f32(state.neural.best_error);
    writer.u32(state.neural.plateau);
    writer.u64(state.neural.growth_events);
    writer.u32(state.neural.input_keys.len() as u32);
    for key in &state.neural.input_keys { writer.u64(*key); }
    writer.u32(state.neural.hidden.len() as u32);
    for neuron in &state.neural.hidden {
        writer.f32(neuron.bias);
        writer.u32(neuron.weights.len() as u32);
        for weight in &neuron.weights { writer.f32(*weight); }
    }
    writer.u32(state.neural.output_weights.len() as u32);
    for weight in &state.neural.output_weights { writer.f32(*weight); }
    writer.f32(state.neural.output_bias);

    let mut bytes = writer.bytes;
    let sum = checksum(&bytes);
    bytes.extend_from_slice(&sum.to_le_bytes());
    bytes
}

fn decode_state(bytes: &[u8]) -> io::Result<CognitiveState> {
    if bytes.len() < STATE_MAGIC.len() + 4 + 8 { return Err(invalid_data()); }
    let payload_len = bytes.len() - 8;
    let expected = u64::from_le_bytes(bytes[payload_len..].try_into().map_err(|_| invalid_data())?);
    if checksum(&bytes[..payload_len]) != expected { return Err(invalid_data()); }
    let mut reader = BinReader::new(&bytes[..payload_len]);
    if reader.take(8)? != STATE_MAGIC { return Err(invalid_data()); }
    let format_version = reader.u32()?;
    if !(1..=STATE_VERSION).contains(&format_version) { return Err(invalid_data()); }
    let mut state = CognitiveState::default();
    state.generation = reader.u64()?;
    state.tick = reader.u64()?;
    state.experiences = reader.u64()?;
    state.meta.log_rate = reader.f64()?;
    let has_average = reader.u8()? != 0;
    let average = reader.f64()?;
    state.meta.error_average = if has_average && average.is_finite() { Some(average) } else { None };
    state.meta.improvements = reader.u64()?;
    state.meta.regressions = reader.u64()?;
    state.structural.growth_events = reader.u64()?;
    state.structural.last_growth_tick = reader.u64()?;
    let has_error = reader.u8()? != 0;
    let prediction_error = reader.f32()?;
    state.last_prediction_error = if has_error && prediction_error.is_finite() { Some(prediction_error) } else { None };
    state.drives.values = reader.string_f32_map()?;
    state.concepts.next_id = reader.u64()?;
    for _ in 0..reader.count()? {
        let id = reader.u64()?; let label = reader.string()?;
        let kind = match reader.u8()? { 0 => substrate::NodeKind::Percept, 1 => substrate::NodeKind::Word, 2 => substrate::NodeKind::Meta, _ => return Err(invalid_data()) };
        let prototype = reader.sparse()?; let observations = reader.u64()?; let activation = reader.f32()?; let last_seen = reader.u64()?;
        state.concepts.nodes.insert(id, substrate::Concept { id, label, kind, prototype, observations, activation, last_seen });
    }
    for _ in 0..reader.count()? {
        let a = reader.u64()?; let b = reader.u64()?; let strength = reader.f32()?;
        if a != b && strength.is_finite() { state.concepts.edges.insert(if a < b { (a, b) } else { (b, a) }, strength.clamp(0.0, 1.0)); }
    }
    for _ in 0..reader.count()? { let word = reader.string()?; let id = reader.u64()?; state.language.lexicon.insert(word, id); }
    for _ in 0..reader.count()? { let word = reader.string()?; let count = reader.u64()?; state.language.frequencies.insert(word, count); }
    for _ in 0..reader.count()? { let concept = reader.u64()?; let action = reader.string()?; let value = reader.f32()?; if value.is_finite() { state.q_values.insert((concept, action), value); } }
    for _ in 0..reader.count()? { let action = reader.string()?; let count = reader.u64()?; state.action_counts.insert(action, count); }
    for _ in 0..reader.count()? {
        let action = reader.string()?; let mean_delta = reader.sparse()?; let samples = reader.u64()?; let error_average = reader.f32()?;
        state.transitions.insert(action, world_model::TransitionModel { mean_delta, samples, error_average });
    }
    if format_version >= 2 {
        state.neural.samples = reader.u64()?;
        state.neural.error_average = reader.f32()?;
        state.neural.best_error = reader.f32()?;
        state.neural.plateau = reader.u32()?;
        state.neural.growth_events = reader.u64()?;
        state.neural.input_keys.clear();
        state.neural.input_index.clear();
        for _ in 0..reader.count()? {
            let key = reader.u64()?;
            let index = state.neural.input_keys.len();
            state.neural.input_keys.push(key);
            state.neural.input_index.insert(key, index);
        }
        state.neural.hidden.clear();
        for _ in 0..reader.count()? {
            let bias = reader.f32()?;
            let mut weights = Vec::new();
            for _ in 0..reader.count()? { weights.push(reader.f32()?); }
            if weights.len() != state.neural.input_keys.len() { return Err(invalid_data()); }
            state.neural.hidden.push(neural::Neuron { weights, bias });
        }
        state.neural.output_weights.clear();
        for _ in 0..reader.count()? { state.neural.output_weights.push(reader.f32()?); }
        state.neural.output_bias = reader.f32()?;
        if state.neural.hidden.len() != state.neural.output_weights.len() { return Err(invalid_data()); }
    }
    if !reader.finished() { return Err(invalid_data()); }
    if !state.meta.log_rate.is_finite() { state.meta.log_rate = 0.05_f64.ln(); }
    Ok(state)
}

fn load_best_state(root: &Path) -> io::Result<Option<CognitiveState>> {
    let mut best: Option<CognitiveState> = None;
    for name in ["state-a.bin", "state-b.bin"] {
        let path = root.join("brainstem").join(name);
        if !path.exists() { continue; }
        let mut bytes = Vec::new();
        match File::open(&path).and_then(|mut file| file.read_to_end(&mut bytes)) {
            Ok(_) => if let Ok(candidate) = decode_state(&bytes) {
                if best.as_ref().map(|current| candidate.generation > current.generation).unwrap_or(true) { best = Some(candidate); }
            },
            Err(error) => return Err(error),
        }
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

    fn temp_brain(label: &str) -> PathBuf {
        let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("411-{label}-{}-{id}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        path
    }

    fn basic_mind(path: &Path) -> Mind {
        let mut mind = Mind::open(path).unwrap();
        mind.register_sense(types::SenseDescriptor::new("vision", types::Modality::Vision));
        mind.register_sense(types::SenseDescriptor::new("hearing", types::Modality::Hearing));
        mind
    }

    #[test]
    fn anatomy_directories_are_created() {
        let path = temp_brain("anatomy");
        let mind = basic_mind(&path);
        for region in ["brainstem", "thalamus", "hippocampus/episodes", "cortex/temporal", "basal-ganglia", "cerebellum"] {
            assert!(path.join(region).is_dir(), "missing {region}");
        }
        drop(mind);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn similar_percepts_reuse_a_learned_concept() {
        let path = temp_brain("concept");
        let mut mind = basic_mind(&path);
        let first = types::Observation::new(1, "vision").number("object.distance", 3.0).number("object.red", 1.0);
        let second = types::Observation::new(2, "vision").number("object.distance", 3.01).number("object.red", 1.0);
        mind.tick(&[first], 0.016).unwrap();
        let after_first = mind.stats().concepts;
        mind.tick(&[second], 0.016).unwrap();
        assert_eq!(mind.stats().concepts, after_first);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn language_acquires_vocabulary_and_associations() {
        let path = temp_brain("language");
        let mut mind = basic_mind(&path);
        let observation = types::Observation::new(1, "hearing").text("speech", "red bird sees blue sky");
        mind.tick(&[observation], 0.016).unwrap();
        assert_eq!(mind.stats().known_words, 5);
        assert!(!mind.related_words("red", 8).is_empty());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn action_catalogue_is_ranked_by_drive_relevance() {
        let path = temp_brain("actions");
        let mut mind = basic_mind(&path);
        mind.register_action(types::ActionAffordance::new("idle", "Do nothing"));
        mind.register_action(types::ActionAffordance::new("eat", "Eat available food").satisfies("hunger", 1.0));
        let observation = types::Observation::new(1, "proprioception").number("drive.hunger", 0.95);
        mind.register_sense(types::SenseDescriptor::new("proprioception", types::Modality::Proprioception));
        let output = mind.tick(&[observation], 0.016).unwrap();
        assert_eq!(output.intents.first().unwrap().action_id, "eat");
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn meta_learning_rate_can_grow_past_its_initial_value() {
        let mut meta = learning::MetaLearner::default();
        let initial = meta.learning_rate();
        meta.observe_error(1.0);
        for index in 1..300 { meta.observe_error(1.0 / (index as f64 + 1.0)); }
        assert!(meta.learning_rate() > initial * 10.0);
        assert!(meta.plastic_step(1.0e30).is_finite());
    }

    #[test]
    fn experiences_and_learned_state_survive_reopen() {
        let path = temp_brain("persistence");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[types::Observation::new(1, "vision").text("visual-label", "oak tree")], 0.016).unwrap();
            assert_eq!(mind.stats().known_words, 2);
        }
        {
            let mut mind = basic_mind(&path);
            assert_eq!(mind.stats().known_words, 2);
            assert_eq!(mind.stats().ticks, 1);
            assert!(path.join("hippocampus/episodes/experience.journal").metadata().unwrap().len() > 0);
            mind.tick(&[types::Observation::new(2, "vision").text("visual-label", "oak tree")], 0.016).unwrap();
            assert_eq!(mind.stats().known_words, 2);
        }
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn journal_recall_returns_bounded_chronological_window() {
        let path = temp_brain("journal-recall");
        {
            let mut mind = basic_mind(&path);
            for tick in 1..=3 {
                let observation = types::Observation::new(tick, "vision")
                    .for_subject("oak")
                    .number("distance", tick as f32);
                mind.tick(&[observation], 0.016).unwrap();
            }
            assert_eq!(mind.stats().journal_events, 3);
        }

        let mind = basic_mind(&path);
        let records = mind.recall_recent(2).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[0].sequence, 2);
        assert_eq!(records[1].sequence, 3);
        assert_eq!(records[0].observation.tick, 2);
        assert_eq!(records[1].observation.tick, 3);
        assert_eq!(records[0].observation.subject, "oak");
        assert_eq!(records[1].observation.features[0].value, types::FeatureValue::Number(3.0));

        let stats = mind.episodic_memory_stats();
        assert_eq!(stats.event_count, 3);
        assert_eq!(stats.first_tick, Some(1));
        assert_eq!(stats.last_tick, Some(3));
        assert_eq!(mind.recall_recent(0).unwrap().len(), 0);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn journal_recovers_incomplete_trailing_frame_only() {
        let path = temp_brain("journal-tail-recovery");
        let valid_len;
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[types::Observation::new(7, "vision").text("label", "red bird")], 0.016).unwrap();
            valid_len = fs::metadata(path.join("hippocampus/episodes/experience.journal")).unwrap().len();
        }

        let mut tail = EVENT_MAGIC.to_vec();
        tail.extend_from_slice(&32_u64.to_le_bytes());
        tail.extend_from_slice(&[0x11, 0x22, 0x33]);
        let tail_len = tail.len() as u64;
        let journal_path = path.join("hippocampus/episodes/experience.journal");
        let mut file = OpenOptions::new().append(true).open(&journal_path).unwrap();
        file.write_all(&tail).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let mind = basic_mind(&path);
        let stats = mind.episodic_memory_stats();
        assert_eq!(stats.event_count, 1);
        assert_eq!(stats.recovered_tail_bytes, tail_len);
        assert_eq!(stats.byte_len, valid_len);
        assert_eq!(fs::metadata(&journal_path).unwrap().len(), valid_len);
        assert_eq!(mind.recall_recent(8).unwrap()[0].observation.tick, 7);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn journal_checksum_corruption_is_reported_without_truncation() {
        let path = temp_brain("journal-corruption");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[types::Observation::new(1, "vision").text("label", "intact")], 0.016).unwrap();
        }

        let journal_path = path.join("hippocampus/episodes/experience.journal");
        let original_len = fs::metadata(&journal_path).unwrap().len();
        let mut file = OpenOptions::new().read(true).write(true).open(&journal_path).unwrap();
        file.seek(SeekFrom::Start((EVENT_MAGIC.len() + 8) as u64)).unwrap();
        let mut byte = [0_u8; 1];
        file.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x01;
        file.seek(SeekFrom::Start((EVENT_MAGIC.len() + 8) as u64)).unwrap();
        file.write_all(&byte).unwrap();
        file.sync_all().unwrap();
        drop(file);

        let error = Mind::open(&path).err().expect("corrupt journal must fail closed");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        assert_eq!(fs::metadata(&journal_path).unwrap().len(), original_len);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn semantic_entities_attributes_and_relations_rebuild_from_journal() {
        let path = temp_brain("semantic-rebuild");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[
                types::Observation::new(10, "vision")
                    .for_subject("agent:alice")
                    .text("kind", "person")
                    .number("health", 10.0)
                    .entity_ref("near", "object:oak"),
            ], 0.016).unwrap();
            mind.tick(&[
                types::Observation::new(11, "vision")
                    .for_subject("object:oak")
                    .text("kind", "tree"),
            ], 0.016).unwrap();
            mind.tick(&[
                types::Observation::new(12, "vision")
                    .for_subject("agent:alice")
                    .number("health", 7.0)
                    .entity_ref("near", "object:oak"),
            ], 0.016).unwrap();

            let alice = mind.entity("agent:alice").unwrap();
            assert_eq!(alice.observation_count, 2);
            assert!(!alice.is_placeholder);
            let oak = mind.entity("object:oak").unwrap();
            assert_eq!(oak.observation_count, 1);
            assert!(!oak.is_placeholder);
            assert_eq!(mind.relations_from("agent:alice").len(), 1);
            assert_eq!(mind.relations_from("agent:alice")[0].observations, 2);
            assert_eq!(mind.relations_from("agent:alice")[0].first_evidence_sequence, 1);
            assert_eq!(mind.relations_from("agent:alice")[0].last_evidence_sequence, 3);
            assert_eq!(mind.attributes_of("agent:alice").len(), 3);
            assert_eq!(mind.semantic_memory_stats().entities, 2);
        }

        let mind = basic_mind(&path);
        let alice = mind.entity("agent:alice").unwrap();
        let oak = mind.entity("object:oak").unwrap();
        assert_eq!(alice.id.0, mind.entity("agent:alice").unwrap().id.0);
        assert_eq!(oak.first_mentioned_tick, 10);
        assert_eq!(oak.last_mentioned_tick, 12);
        assert_eq!(oak.first_observed_tick, Some(11));
        assert_eq!(oak.last_observed_tick, Some(11));
        let health = mind.attributes_of("agent:alice").into_iter()
            .filter(|fact| fact.name == "health").collect::<Vec<_>>();
        assert_eq!(health.len(), 2, "conflicting observations must remain separate facts");
        assert!(health.iter().any(|fact| fact.value == types::FeatureValue::Number(10.0)));
        assert!(health.iter().any(|fact| fact.value == types::FeatureValue::Number(7.0)));
        assert_eq!(mind.relations_to("object:oak")[0].subject_key, "agent:alice");
        assert_eq!(mind.recall_event(1).unwrap().unwrap().observation.features[2].value,
            types::FeatureValue::EntityRef("object:oak".into()));
        assert!(mind.recall_event(99).unwrap().is_none());
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn semantic_secondary_indexes_query_attributes_and_relation_predicates() {
        let path = temp_brain("semantic-secondary-indexes");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[
                types::Observation::new(1, "vision")
                    .for_subject("agent:alice")
                    .number("health", 10.0)
                    .entity_ref("near", "object:oak"),
            ], 0.016).unwrap();
            mind.tick(&[
                types::Observation::new(2, "vision")
                    .for_subject("agent:bob")
                    .number("health", 10.0),
            ], 0.016).unwrap();
            mind.tick(&[
                types::Observation::new(3, "vision")
                    .for_subject("agent:alice")
                    .number("health", 7.0)
                    .entity_ref("near", "object:pond"),
            ], 0.016).unwrap();

            assert_eq!(mind.entities_with_attribute("health", &types::FeatureValue::Number(10.0))
                .iter().map(|entity| entity.key.as_str()).collect::<Vec<_>>(),
                vec!["agent:alice", "agent:bob"]);
            assert_eq!(mind.entities_with_attribute("health", &types::FeatureValue::Number(7.0))
                .iter().map(|entity| entity.key.as_str()).collect::<Vec<_>>(),
                vec!["agent:alice"]);
            assert_eq!(mind.relations_with_predicate("near").len(), 2);
            assert_eq!(mind.relations_from("agent:alice").len(), 2);
            assert_eq!(mind.relations_to("object:oak").len(), 1);
        }

        let mind = basic_mind(&path);
        assert_eq!(mind.entities_with_attribute("health", &types::FeatureValue::Number(10.0)).len(), 2);
        assert_eq!(mind.relations_with_predicate("near").len(), 2);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn semantic_unknown_targets_remain_placeholders_until_observed() {
        let path = temp_brain("semantic-placeholder");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[
                types::Observation::new(4, "vision")
                    .for_subject("agent:one")
                    .entity_ref("looking_at", "unknown:target"),
            ], 0.016).unwrap();
            let target = mind.entity("unknown:target").unwrap();
            assert!(target.is_placeholder);
            assert_eq!(target.reference_count, 1);
            mind.tick(&[
                types::Observation::new(5, "vision").for_subject("unknown:target").flag("visible", true),
            ], 0.016).unwrap();
            let target = mind.entity("unknown:target").unwrap();
            assert!(!target.is_placeholder);
            assert_eq!(target.observation_count, 1);
            assert_eq!(target.reference_count, 1);
        }
        let mind = basic_mind(&path);
        assert!(!mind.entity("unknown:target").unwrap().is_placeholder);
        assert_eq!(mind.semantic_memory_stats().placeholders, 0);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn neural_substrate_learns_and_expands_its_input_space() {
        let mut network = neural::AdaptiveNetwork::default();
        let meta = learning::MetaLearner::default();
        let mut input = substrate::SparseVector::default();
        input.add(substrate::feature_key("body.position.x"), 0.75);
        let initial_error = (0.7_f32 - network.predict(&input)).abs();
        for _ in 0..160 {
            network.train(&input, 0.7, &meta);
        }
        let learned_error = (0.7_f32 - network.predict(&input)).abs();
        assert!(learned_error < initial_error, "network failed to reduce prediction error");

        let dimensions = network.input_dimensions();
        input.add(substrate::feature_key("body.velocity.x"), -0.25);
        network.train(&input, 0.4, &meta);
        assert_eq!(network.input_dimensions(), dimensions + 1);
        assert!(network.parameter_count() > 0);
    }

    #[test]
    fn learned_neural_parameters_survive_restart() {
        let path = temp_brain("neural-persistence");
        let input_key;
        let expected;
        {
            let mut mind = basic_mind(&path);
            let mut input = substrate::SparseVector::default();
            input_key = substrate::feature_key("learned-feature");
            input.add(input_key, 0.8);
            for _ in 0..160 {
                let meta = mind.state.meta.clone();
                mind.state.neural.train(&input, 0.65, &meta);
            }
            expected = mind.state.neural.predict(&input);
            mind.save().unwrap();
        }
        let mind = basic_mind(&path);
        let mut input = substrate::SparseVector::default();
        input.add(input_key, 0.8);
        assert!(mind.state.neural.samples >= 160);
        assert!((mind.state.neural.predict(&input) - expected).abs() < 1.0e-6);
        let _ = fs::remove_dir_all(path);
    }

    #[test]
    fn corrupted_snapshot_falls_back_to_previous_slot() {
        let path = temp_brain("recovery");
        {
            let mut mind = basic_mind(&path);
            mind.tick(&[types::Observation::new(1, "vision").number("x", 1.0)], 0.016).unwrap();
            mind.tick(&[types::Observation::new(2, "vision").number("x", 1.1)], 0.016).unwrap();
        }
        let newest = path.join("brainstem/state-a.bin");
        if newest.exists() { fs::write(newest, b"corrupt").unwrap(); }
        let mind = basic_mind(&path);
        assert!(mind.stats().ticks >= 1);
        let _ = fs::remove_dir_all(path);
    }
}
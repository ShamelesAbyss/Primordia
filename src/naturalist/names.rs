//! Procedural nomenclature: pseudo-Latin binomials, common names and
//! one-line behavioural descriptions, all derived deterministically from a
//! [`Fingerprint`].
//!
//! Names follow a small grammar modelled on real taxonomy:
//!
//! * **Genus** = `root (+ linker syllable) + suffix`, e.g. `Cyclo·li·dermis`.
//!   The root is chosen from a pool matching the dominant trait (filament →
//!   *Nemato-*, ring → *Anulo-*, fast → *Dromo-* …); suffix and linker come
//!   from the fingerprint hash. Each suffix has a grammatical gender.
//! * **Epithet** = a Latin adjective describing a salient trait (*velox*,
//!   *filiformis*, *gyrans*, *fissilis*, colour words …), declined to agree
//!   with the genus gender (*elongatus / elongata / elongatum*).
//! * **Family** = genus stem + *-idae* (named after its type genus, as in
//!   zoology).

use super::fingerprint::Fingerprint;

/// Grammatical gender of a genus name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gender {
    Masculine,
    Feminine,
    Neuter,
}

/// splitmix64: tiny, high-quality deterministic PRNG for name generation.
#[derive(Clone, Debug)]
pub struct NameRng(u64);

impl NameRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[(self.next_u64() % items.len() as u64) as usize]
    }
    pub fn chance(&mut self, p: f64) -> bool {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 <= p
    }
}

/// Salient traits used by the grammar, ordered by priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trait {
    Fast,
    Spinning,
    Pulsing,
    Splitting,
    Filament,
    Ring,
    Round,
    Ragged,
    Large,
    Tiny,
    Still,
}

/// Is the mass concentrated in the outer rings (a hollow / annular body)?
pub fn is_ring(fp: &Fingerprint) -> bool {
    let p = &fp.radial_profile;
    let inner: f32 = p[..3].iter().sum();
    let outer: f32 = p[4..].iter().sum();
    outer > 0.0 && inner < 0.12 && outer > 0.6
}

/// The fingerprint's traits, most distinctive first.
pub fn traits(fp: &Fingerprint) -> Vec<Trait> {
    let mut t = Vec::new();
    if fp.speed > 0.35 {
        t.push(Trait::Fast);
    }
    if fp.turning > 0.25 && fp.speed > 0.05 {
        t.push(Trait::Spinning);
    }
    if fp.pulsation > 0.18 {
        t.push(Trait::Pulsing);
    }
    if fp.fission_rate > 1.0 {
        t.push(Trait::Splitting);
    }
    if fp.eccentricity > 0.9 || fp.compactness < 0.2 {
        t.push(Trait::Filament);
    } else if is_ring(fp) {
        t.push(Trait::Ring);
    } else if fp.compactness > 0.55 && fp.eccentricity < 0.6 {
        t.push(Trait::Round);
    } else {
        t.push(Trait::Ragged);
    }
    if fp.area > 150.0 {
        t.push(Trait::Large);
    } else if fp.area < 10.0 {
        t.push(Trait::Tiny);
    }
    if fp.speed < 0.02 {
        t.push(Trait::Still);
    }
    t
}

fn genus_roots(t: Trait) -> &'static [&'static str] {
    match t {
        Trait::Fast => &["Dromo", "Tachy", "Ocy", "Celeri"],
        Trait::Spinning => &["Gyro", "Helico", "Strobo", "Dino"],
        Trait::Pulsing => &["Sphygmo", "Cardio", "Palpi"],
        Trait::Splitting => &["Schizo", "Fissi", "Dicho"],
        Trait::Filament => &["Nemato", "Spiro", "Taenio", "Fili", "Lepto"],
        Trait::Ring => &["Anulo", "Cyrto", "Stephano", "Cyclo"],
        Trait::Round => &["Sphaero", "Globo", "Cocco", "Cyclo"],
        Trait::Ragged => &["Amoebo", "Rhizo", "Lobo", "Clado"],
        Trait::Large => &["Mega", "Macro"],
        Trait::Tiny => &["Micro", "Nano"],
        Trait::Still => &["Sessili", "Lith", "Stato"],
    }
}

const LINKERS: [&str; 10] = ["", "", "", "li", "ra", "ve", "to", "ca", "mi", "no"];

const SUFFIXES: [(&str, Gender); 16] = [
    ("dermis", Gender::Feminine),
    ("phora", Gender::Feminine),
    ("monas", Gender::Feminine),
    ("cystis", Gender::Feminine),
    ("ella", Gender::Feminine),
    ("ina", Gender::Feminine),
    ("opsis", Gender::Feminine),
    ("spira", Gender::Feminine),
    ("coccus", Gender::Masculine),
    ("morphus", Gender::Masculine),
    ("plastus", Gender::Masculine),
    ("cyclus", Gender::Masculine),
    ("nema", Gender::Neuter),
    ("zoon", Gender::Neuter),
    ("plasma", Gender::Neuter),
    ("ium", Gender::Neuter),
];

/// Gender of a generated genus name, inferred from its suffix.
pub fn gender_of(genus: &str) -> Gender {
    SUFFIXES
        .iter()
        .find(|(s, _)| genus.ends_with(s))
        .map(|&(_, g)| g)
        .unwrap_or(Gender::Feminine)
}

/// Generate a genus name for a type fingerprint.
pub fn genus_name(fp: &Fingerprint) -> String {
    let mut rng = NameRng::new(fp.hash() ^ 0x6e75_7300);
    let traits = traits(fp);
    // Prefer the most distinctive trait, sometimes the second one.
    let lead = if traits.len() > 1 && rng.chance(0.3) {
        traits[1]
    } else {
        traits[0]
    };
    let root = *rng.pick(genus_roots(lead));
    let link = *rng.pick(&LINKERS);
    let (suffix, _) = *rng.pick(&SUFFIXES);
    join_root(root, link, suffix)
}

fn join_root(root: &str, link: &str, suffix: &str) -> String {
    let mut s = String::from(root);
    s.push_str(link);
    // Avoid vowel pile-ups like "Spiro" + "opsis" → "Spiropsis".
    let starts_vowel = suffix.starts_with(['a', 'e', 'i', 'o', 'u']);
    if starts_vowel && s.ends_with(['a', 'e', 'i', 'o', 'u']) {
        s.pop();
    }
    s.push_str(suffix);
    s
}

/// Family name from a type genus: stem + "idae" (e.g. Cyclodermis → Cyclodermidae).
pub fn family_name(genus: &str) -> String {
    const STEMS: [(&str, &str); 16] = [
        ("dermis", "derm"),
        ("phora", "phor"),
        ("monas", "monad"),
        ("cystis", "cyst"),
        ("ella", "ell"),
        ("ina", "in"),
        ("opsis", "ops"),
        ("spira", "spir"),
        ("coccus", "cocc"),
        ("morphus", "morph"),
        ("plastus", "plast"),
        ("cyclus", "cycl"),
        ("nema", "nemat"),
        ("zoon", "zo"),
        ("plasma", "plasmat"),
        ("ium", ""),
    ];
    let mut stem = STEMS
        .iter()
        .find_map(|(suf, st)| genus.strip_suffix(suf).map(|b| format!("{b}{st}")))
        .unwrap_or_else(|| genus.to_string());
    while stem.ends_with(['a', 'e', 'i', 'o', 'u']) {
        stem.pop();
    }
    format!("{stem}idae")
}

/// Latin adjective in (masculine, feminine, neuter) forms.
type Adj = (&'static str, &'static str, &'static str);

fn epithets(t: Trait) -> &'static [Adj] {
    match t {
        Trait::Fast => &[
            ("velox", "velox", "velox"),
            ("vagans", "vagans", "vagans"),
            ("cursor", "cursor", "cursor"),
            ("fugax", "fugax", "fugax"),
        ],
        Trait::Spinning => &[
            ("gyrans", "gyrans", "gyrans"),
            ("volvens", "volvens", "volvens"),
            ("tortus", "torta", "tortum"),
        ],
        Trait::Pulsing => &[
            ("pulsans", "pulsans", "pulsans"),
            ("tremulus", "tremula", "tremulum"),
            ("cordatus", "cordata", "cordatum"),
        ],
        Trait::Splitting => &[
            ("fissilis", "fissilis", "fissile"),
            ("fractus", "fracta", "fractum"),
            ("prolifer", "prolifera", "proliferum"),
        ],
        Trait::Filament => &[
            ("elongatus", "elongata", "elongatum"),
            ("filiformis", "filiformis", "filiforme"),
            ("tenuis", "tenuis", "tenue"),
        ],
        Trait::Ring => &[
            ("anularis", "anularis", "anulare"),
            ("cavus", "cava", "cavum"),
            ("coronatus", "coronata", "coronatum"),
        ],
        Trait::Round => &[
            ("globosus", "globosa", "globosum"),
            ("rotundus", "rotunda", "rotundum"),
            ("orbicularis", "orbicularis", "orbiculare"),
        ],
        Trait::Ragged => &[
            ("lobatus", "lobata", "lobatum"),
            ("informis", "informis", "informe"),
            ("ramosus", "ramosa", "ramosum"),
        ],
        Trait::Large => &[
            ("magnus", "magna", "magnum"),
            ("giganteus", "gigantea", "giganteum"),
        ],
        Trait::Tiny => &[
            ("minutus", "minuta", "minutum"),
            ("parvulus", "parvula", "parvulum"),
        ],
        Trait::Still => &[
            ("lentus", "lenta", "lentum"),
            ("tranquillus", "tranquilla", "tranquillum"),
            ("sessilis", "sessilis", "sessile"),
        ],
    }
}

const COLOUR_EPITHETS: [Adj; 13] = [
    ("cyaneus", "cyanea", "cyaneum"),
    ("viridis", "viridis", "viride"),
    ("purpureus", "purpurea", "purpureum"),
    ("ruber", "rubra", "rubrum"),
    ("caeruleus", "caerulea", "caeruleum"),
    ("aureus", "aurea", "aureum"),
    ("violaceus", "violacea", "violaceum"),
    ("aurantius", "aurantia", "aurantium"),
    ("thalassinus", "thalassina", "thalassinum"),
    ("prasinus", "prasina", "prasinum"),
    ("roseus", "rosea", "roseum"),
    ("niger", "nigra", "nigrum"),
    ("albus", "alba", "album"),
];

fn decline(adj: Adj, g: Gender) -> &'static str {
    match g {
        Gender::Masculine => adj.0,
        Gender::Feminine => adj.1,
        Gender::Neuter => adj.2,
    }
}

/// Candidate epithets for a fingerprint in a genus, best first. Deterministic.
pub fn epithet_candidates(fp: &Fingerprint, genus: &str) -> Vec<String> {
    let g = gender_of(genus);
    let mut rng = NameRng::new(fp.hash() ^ 0x0e71_7e70);
    let mut out: Vec<String> = Vec::new();
    for t in traits(fp) {
        let pool = epithets(t);
        let start = (rng.next_u64() % pool.len() as u64) as usize;
        for k in 0..pool.len() {
            let e = decline(pool[(start + k) % pool.len()], g).to_string();
            if !out.contains(&e) {
                out.push(e);
            }
        }
    }
    let colour = decline(COLOUR_EPITHETS[fp.dominant_channel % 13], g).to_string();
    // Colour words are good but less telling than behaviour: slot second.
    let at = out.len().min(1);
    if !out.contains(&colour) {
        out.insert(at, colour);
    }
    out
}

/// Fully procedural epithet (fallback when every descriptive one is taken).
pub fn procedural_epithet(seed: u64, genus: &str) -> String {
    const ON: [&str; 12] = [
        "t", "v", "l", "m", "r", "s", "c", "n", "ph", "qu", "st", "gr",
    ];
    const NU: [&str; 5] = ["a", "e", "i", "o", "u"];
    let mut rng = NameRng::new(seed);
    let mut s = String::new();
    for _ in 0..2 {
        s.push_str(rng.pick(&ON));
        s.push_str(rng.pick(&NU));
    }
    s.push_str(rng.pick(&["l", "r", "n", "c", "v"]));
    s.push_str(match gender_of(genus) {
        Gender::Masculine => "us",
        Gender::Feminine => "a",
        Gender::Neuter => "um",
    });
    s
}

/// English vernacular name, e.g. "darting teal thread".
pub fn common_name(fp: &Fingerprint, colour: &str) -> String {
    let t = traits(fp);
    let has = |x: Trait| t.contains(&x);
    let mut rng = NameRng::new(fp.hash() ^ 0xc0_4401);
    let adj = if has(Trait::Fast) {
        *rng.pick(&["darting", "racing", "comet"])
    } else if has(Trait::Spinning) {
        *rng.pick(&["whirling", "spinning", "eddy"])
    } else if has(Trait::Pulsing) {
        *rng.pick(&["pulsing", "beating", "breathing"])
    } else if has(Trait::Splitting) {
        *rng.pick(&["budding", "splitting", "fecund"])
    } else if has(Trait::Still) {
        *rng.pick(&["resting", "anchored", "sleeping"])
    } else {
        *rng.pick(&["drifting", "wandering", "creeping"])
    };
    let noun = if has(Trait::Filament) {
        *rng.pick(&["thread", "ribbon", "worm", "streamer"])
    } else if has(Trait::Ring) {
        *rng.pick(&["halo", "ring", "wreath"])
    } else if has(Trait::Round) {
        *rng.pick(&["orb", "bead", "pearl", "spore"])
    } else {
        *rng.pick(&["amoeba", "blot", "cloudlet", "lobe"])
    };
    format!("{adj} {colour} {noun}")
}

/// One-line behavioural description, e.g.
/// "a fast, elongated drifter that splits often".
pub fn describe(fp: &Fingerprint) -> String {
    let t = traits(fp);
    let has = |x: Trait| t.contains(&x);
    let mut adjs: Vec<&str> = Vec::new();
    if has(Trait::Large) {
        adjs.push("large");
    } else if has(Trait::Tiny) {
        adjs.push("tiny");
    }
    if has(Trait::Fast) {
        adjs.push("fast");
    } else if has(Trait::Still) {
        adjs.push("sedentary");
    } else if fp.speed < 0.12 {
        adjs.push("slow");
    }
    adjs.push(if has(Trait::Filament) {
        "elongated"
    } else if has(Trait::Ring) {
        "hollow, ring-shaped"
    } else if has(Trait::Round) {
        "rounded"
    } else {
        "irregular"
    });
    let noun = if has(Trait::Still) {
        "colonist"
    } else if has(Trait::Spinning) {
        "spinner"
    } else if has(Trait::Fast) {
        "glider"
    } else {
        "drifter"
    };
    let mut clauses: Vec<&str> = Vec::new();
    if has(Trait::Splitting) {
        clauses.push(if fp.fission_rate > 3.0 {
            "splits often"
        } else {
            "occasionally divides"
        });
    }
    if has(Trait::Pulsing) {
        clauses.push("pulses rhythmically");
    }
    if has(Trait::Spinning) && !has(Trait::Still) {
        clauses.push("turns constantly");
    }
    let article = match adjs.first().and_then(|a| a.chars().next()) {
        Some('a' | 'e' | 'i' | 'o' | 'u') => "an",
        _ => "a",
    };
    let mut s = format!("{article} {} {noun}", adjs.join(", "));
    if !clauses.is_empty() {
        s.push_str(" that ");
        s.push_str(&clauses.join(" and "));
    }
    s
}

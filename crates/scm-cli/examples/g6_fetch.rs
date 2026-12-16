use clap::Parser;
use parquet::file::reader::{FileReader, SerializedFileReader};
use parquet::record::{Row, RowAccessor};
use parquet::schema::parser::parse_message_type;
use serde::{Deserialize, Serialize, Serializer, ser::SerializeMap};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::{env, fs, io, time::Duration};
use unicode_normalization::UnicodeNormalization;

const DATASET: &str = "oxford-iiit-pet";
const HF_ID: &str = "timm/oxford-iiit-pet";
const REVISION: &str = "089695c834a7deb60505b7cc506672db1c31a6aa";
const LICENSE: &str = "cc-by-sa-4.0";
const SPLITS: [&str; 2] = ["train", "test"];
const CLASSES: &str = "abyssinian american_bulldog american_pit_bull_terrier basset_hound beagle
bengal birman bombay boxer british_shorthair chihuahua egyptian_mau english_cocker_spaniel
english_setter german_shorthaired great_pyrenees havanese japanese_chin keeshond leonberger
maine_coon miniature_pinscher newfoundland persian pomeranian pug ragdoll russian_blue
saint_bernard samoyed scottish_terrier shiba_inu siamese sphynx staffordshire_bull_terrier
wheaten_terrier yorkshire_terrier";
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
pub(crate) struct Args {
    #[arg(long, default_value = "~/.cache/scm-g6")]
    dest: PathBuf,
    #[arg(long)]
    classes: Option<usize>,
    #[arg(long)]
    per_class: Option<usize>,
    #[arg(long, default_value = "0", allow_hyphen_values = true)]
    seed: String,
    #[arg(long, default_value = REVISION)]
    revision: String,
    #[arg(long)]
    force: bool,
}

// CPython uses MT19937 with integer seeds split into little-endian 32-bit words.
pub(crate) struct PythonRandom([u32; 624], usize);

impl PythonRandom {
    pub(crate) fn new(words: &[u32]) -> Self {
        let mut state = [19650218u32; 624];
        for i in 1..624 {
            state[i] = 1812433253u32
                .wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        let mut i = 1;
        for (rounds, multiplier) in [(624, 1664525u32), (623, 1566083941)] {
            for j in 0..rounds {
                let mixed = state[i] ^ multiplier.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30));
                let word = j % words.len();
                state[i] = if rounds == 624 {
                    mixed.wrapping_add(words[word]).wrapping_add(word as u32)
                } else {
                    mixed.wrapping_sub(i as u32)
                };
                i += 1;
                if i == 624 {
                    state[0] = state[623];
                    i = 1;
                }
            }
        }
        state[0] = 0x80000000;
        Self(state, 624)
    }

    fn below(&mut self, n: u32) -> usize {
        loop {
            let Self(state, index) = self;
            if *index == 624 {
                for i in 0..624 {
                    let bits = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff);
                    state[i] = state[(i + 397) % 624] ^ (bits >> 1) ^ (0x9908b0df * (bits & 1));
                }
                *index = 0;
            }
            let mut bits = state[*index];
            *index += 1;
            bits ^= bits >> 11;
            bits ^= (bits << 7) & 0x9d2c5680;
            bits ^= (bits << 15) & 0xefc60000;
            bits ^= bits >> 18;
            let pick = bits >> n.leading_zeros();
            if pick < n {
                return pick as usize;
            }
        }
    }

    pub(crate) fn sample<T: Clone>(&mut self, mut pool: Vec<T>, budget: usize) -> Vec<T> {
        // Match random.sample's choice between a shrinking pool and rejection sampling.
        let mut threshold = 21;
        if budget > 5 {
            let power = (3 * budget).next_power_of_two();
            threshold += power << (power.trailing_zeros() % 2);
        }
        if pool.len() <= threshold {
            return (0..budget)
                .map(|_| {
                    let pick = self.below(pool.len() as u32);
                    pool.swap_remove(pick)
                })
                .collect();
        }
        let mut selected = HashSet::new();
        (0..budget)
            .map(|_| {
                loop {
                    let pick = self.below(pool.len() as u32);
                    if selected.insert(pick) {
                        break pool[pick].clone();
                    }
                }
            })
            .collect()
    }
}

pub(crate) fn seed_words(seed: &str) -> Result<(Box<serde_json::value::RawValue>, Vec<u32>)> {
    let seed = seed.trim();
    let digits = seed.strip_prefix(['+', '-']).unwrap_or(seed);
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(format!("argument --seed: invalid int value: '{seed}'").into());
    }
    let digits = digits.trim_start_matches('0');
    if seed.starts_with('-') && !digits.is_empty() {
        return Err("--seed must be >= 0".into());
    }
    let mut words = vec![0];
    for digit in digits.bytes() {
        let mut carry = u64::from(digit - b'0');
        for word in &mut words {
            carry += u64::from(*word) * 10;
            *word = carry as u32;
            carry >>= 32;
        }
        if carry != 0 {
            words.push(carry as u32);
        }
    }
    let json = if digits.is_empty() { "0" } else { digits };
    Ok((
        serde_json::value::RawValue::from_string(json.into())?,
        words,
    ))
}

type Seed = serde_json::value::RawValue;
type Selection = Vec<[HashSet<String>; 2]>;

fn select(
    pools: Vec<[Vec<String>; 2]>,
    classes: usize,
    cap: Option<usize>,
    words: &[u32],
) -> Selection {
    let mut rng = PythonRandom::new(words);
    pools
        .into_iter()
        .take(classes)
        .map(|[train, test]| {
            let mut pick = |split: usize, mut pool: Vec<String>| {
                pool.sort_unstable();
                let budget = cap.map_or(pool.len(), |cap| cap / 2 + cap % 2 * (1 - split));
                let chosen = if pool.len() > budget {
                    rng.sample(pool, budget)
                } else {
                    pool
                };
                chosen.into_iter().collect()
            };
            [pick(0, train), pick(1, test)]
        })
        .collect()
}

fn resolve(path: &Path) -> io::Result<PathBuf> {
    match path.canonicalize() {
        Ok(path) => Ok(path),
        Err(err) if err.kind() == io::ErrorKind::NotFound => {
            let parent = path.parent().ok_or(err)?;
            let parent = resolve(parent)?;
            match path.file_name() {
                Some(name) => Ok(parent.join(name)),
                None => Ok(parent.parent().unwrap_or(&parent).to_owned()),
            }
        }
        Err(err) => Err(err),
    }
}

fn file_name(id: &str, bytes: &[u8]) -> Result<String> {
    let normalized: String = id.nfc().collect();
    let name = normalized.rsplit(['/', '\\']).next().unwrap_or_default();
    if name.is_empty() || name.starts_with('.') {
        return Err(format!("image_id {id:?} is not a usable file name").into());
    }
    if let Some((stem, extension)) = name.rsplit_once('.') {
        match extension.to_lowercase().as_str() {
            "jpeg" => return Ok(format!("{stem}.jpg")),
            ext @ ("bmp" | "gif" | "jpg" | "png" | "tif" | "tiff" | "webp") => {
                return Ok(format!("{stem}.{ext}"));
            }
            _ => {}
        }
    }
    let signatures: &[(&[u8], &str)] = &[
        (b"\xff\xd8\xff", "jpg"),
        (b"\x89PNG\r\n\x1a\n", "png"),
        (b"GIF87a", "gif"),
        (b"GIF89a", "gif"),
        (b"BM", "bmp"),
        (b"II*\0", "tif"),
        (b"MM\0*", "tif"),
    ];
    let extension = if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
        "webp"
    } else {
        signatures
            .iter()
            .find(|(magic, _)| bytes.starts_with(magic))
            .map(|(_, ext)| *ext)
            .ok_or("image bytes are not a jpeg, png, gif, webp, bmp, or tiff")?
    };
    Ok(format!("{name}.{extension}"))
}

fn get(agent: &ureq::Agent, url: &str) -> Result<ureq::BodyReader<'static>> {
    let response = agent
        .get(url)
        .call()
        .map_err(|err| format!("GET {url}: {err}"))?;
    if !response.status().is_success() {
        return Err(format!("GET {url}: HTTP {}", response.status().as_u16()).into());
    }
    Ok(response.into_body().into_reader())
}

#[derive(Deserialize)]
struct Entry {
    path: String,
}

#[derive(Serialize)]
struct Item {
    item_id: String,
    split: &'static str,
    label: &'static str,
}

fn warn_counts(n_train: usize, n_test: usize) {
    if (n_train, n_test) != (3680, 3669) {
        eprintln!(
            "warning: pinned card counts are train 3680 / test 3669; parquet has train {n_train} / test {n_test}"
        );
    }
}

fn sidecars(
    root: &Path,
    options: &Args,
    classes: usize,
    seed: Option<&Seed>,
    items: Vec<Item>,
) -> Result<()> {
    let selection = if seed.is_some() {
        "seeded_per_class"
    } else {
        "official"
    };
    let n_train = items.iter().filter(|item| item.split == "train").count();
    let n_test = items.len() - n_train;
    if seed.is_none() {
        warn_counts(n_train, n_test);
    }
    let n_classes = options.classes.unwrap_or_else(|| {
        items
            .iter()
            .map(|item| item.label)
            .collect::<HashSet<_>>()
            .len()
    });
    macro_rules! write_json {
        ($file:literal, $ascii:literal, $($key:ident: $value:expr),+ $(,)?) => {{
            let mut output = Vec::new();
            let mut serializer = serde_json::Serializer::pretty(&mut output);
            let mut map = serializer.serialize_map(None)?;
            $(map.serialize_entry(stringify!($key), &$value)?;)+
            if let Some(seed) = seed {
                map.serialize_entry("seed", seed)?;
                if let Some(cap) = options.per_class {
                    map.serialize_entry("per_class", &cap)?;
                }
            }
            map.end()?;
            let mut json = String::from_utf8(output)?;
            if $ascii {
                let mut escaped = String::new();
                for unit in json.encode_utf16() {
                    if unit >= 127 {
                        write!(escaped, "\\u{unit:04x}")?;
                    } else {
                        escaped.push(char::from(unit as u8));
                    }
                }
                json = escaped;
            }
            json.push('\n');
            fs::write(root.join($file), json)?;
        }};
    }
    write_json!("holdout.json", false, schema_version: 1, dataset: DATASET, hf_id: HF_ID,
        revision: options.revision, license: LICENSE, split_kind: "official", selection: selection,
        n_classes: classes, items: items);
    write_json!("source.json", true, hf_id: HF_ID, revision: options.revision,
        license: LICENSE, license_name: "CC BY-SA 4.0",
        attribution: "O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, Cats and Dogs, CVPR 2012",
        n_images: items.len(), n_train: n_train, n_test: n_test, n_classes: n_classes,
        selection: selection);
    Ok(())
}

fn row_id<'a>(
    row: &'a Row,
    column: usize,
    path: &str,
    number: usize,
    classes: usize,
) -> Result<(usize, &'a str)> {
    let label = row.get_long(column)?;
    if !(0..classes as i64).contains(&label) {
        return Err(format!("{path} row {number} label {label} is outside 0..36").into());
    }
    let id = row
        .get_string(column + 1)
        .ok()
        .filter(|id| !id.trim().is_empty())
        .ok_or_else(|| format!("{path} row {number} has no image_id"))?;
    Ok((label as usize, id))
}

fn write_shard(
    reader: &impl FileReader,
    (split, path): (usize, &str),
    root: &Path,
    labels: &[&'static str],
    keep: Option<&Selection>,
    items: &mut Vec<Item>,
) -> Result<()> {
    for (number, row) in reader.get_row_iter(None)?.enumerate() {
        let row = row?;
        let (label, id) = row_id(&row, 1, path, number, labels.len())?;
        if keep.is_some_and(|keep| {
            !keep
                .get(label)
                .is_some_and(|splits| splits[split].contains(id))
        }) {
            continue;
        }
        let blob = row.get_group(0)?.get_bytes(0)?.data();
        let label = labels[label];
        let item_id = format!("{label}/{}", file_name(id, blob)?);
        let path = root.join("images").join(&item_id);
        if path.exists() {
            return Err(format!("duplicate item_id {item_id}").into());
        }
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, blob)?;
        items.push(Item {
            item_id,
            split: SPLITS[split],
            label,
        });
    }
    Ok(())
}

pub(crate) fn fetch(endpoint: &str, dest: &Path, options: &Args, repo: &Path) -> Result<PathBuf> {
    let endpoint = endpoint.trim().trim_end_matches('/');
    let tls = ureq::tls::TlsConfig::builder();
    #[cfg(windows)]
    let tls = tls.provider(ureq::tls::TlsProvider::NativeTls);
    #[cfg(not(windows))]
    let tls = tls
        .provider(ureq::tls::TlsProvider::Rustls)
        .root_certs(ureq::tls::RootCerts::PlatformVerifier);
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .tls_config(tls.build())
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .build()
        .into();
    fetch_with(dest, options, repo, |route| {
        if !endpoint.starts_with("https://") && !endpoint.starts_with("http://") {
            return Err("HF_ENDPOINT must be an http or https URL".into());
        }
        get(&agent, &format!("{endpoint}{route}"))
    })
}

pub(crate) fn fetch_with<R: io::Read>(
    dest: &Path,
    options: &Args,
    repo: &Path,
    get: impl Fn(&str) -> Result<R>,
) -> Result<PathBuf> {
    let labels: Vec<_> = CLASSES.split_whitespace().collect();
    let classes = options.classes.unwrap_or(labels.len());
    if !(1..=labels.len()).contains(&classes) {
        return Err("--classes must be from 1 to 37".into());
    }
    if options.per_class == Some(0) {
        return Err("--per-class must be >= 1".into());
    }
    let (seed, words) = seed_words(&options.seed)?;
    let subset = options.classes.is_some() || options.per_class.is_some();
    let seed = subset.then_some(seed);
    let dest = if let Ok(relative) = dest.strip_prefix("~") {
        #[allow(deprecated)] // Matches HOME with a passwd fallback on Unix.
        env::home_dir()
            .ok_or("home directory is unavailable")?
            .join(relative)
    } else {
        env::current_dir()?.join(dest)
    };
    let repo = repo.canonicalize()?;
    let root = resolve(&dest.join(DATASET))?;
    for path in [resolve(&dest)?, root.clone()] {
        if path.starts_with(&repo) {
            return Err(format!(
                "dataset cache {} is inside the repo; keep images and embeddings outside it",
                path.display()
            )
            .into());
        }
    }
    let images = root.join("images");
    if !options.force && images.exists() && images.read_dir()?.next().is_some() {
        return Err(format!(
            "{} already has images; pass --force to replace them",
            images.display()
        )
        .into());
    }
    let mut revision = String::new();
    for byte in options.revision.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
            revision.push(char::from(byte));
        } else {
            write!(revision, "%{byte:02X}")?;
        }
    }
    let entries: Vec<Entry> =
        serde_json::from_reader(get(&format!("/api/datasets/{HF_ID}/tree/{revision}/data"))?)?;
    fs::create_dir_all(&root)?;
    let staging = tempfile::tempdir_in(&root)?;
    let stage = staging.path();
    let mut items = Vec::new();
    let projection = subset
        .then(|| {
            parse_message_type(
                "message schema { OPTIONAL INT64 label; OPTIONAL BINARY image_id (UTF8); }",
            )
        })
        .transpose()?;
    let mut shards = Vec::new();
    let mut pools = vec![[Vec::new(), Vec::new()]; labels.len()];
    for (split, name) in SPLITS.into_iter().enumerate() {
        let prefix = format!("data/{name}-");
        let mut paths: Vec<_> = entries
            .iter()
            .map(|entry| &entry.path)
            .filter(|path| path.starts_with(&prefix) && path.ends_with(".parquet"))
            .collect();
        paths.sort_unstable();
        if paths.is_empty() {
            return Err(format!("no {prefix}*.parquet at {HF_ID}@{revision}").into());
        }
        for path in paths {
            let mut file = tempfile::tempfile_in(stage)?;
            let url = format!("/datasets/{HF_ID}/resolve/{revision}/{path}");
            io::copy(&mut get(&url)?, &mut file)?;
            let reader = SerializedFileReader::new(file)?;
            if let Some(projection) = &projection {
                for (number, row) in reader.get_row_iter(Some(projection.clone()))?.enumerate() {
                    let row = row?;
                    let (label, id) = row_id(&row, 0, path, number, labels.len())?;
                    pools[label][split].push(id.to_owned());
                }
                shards.push((split, path, reader));
            } else {
                write_shard(&reader, (split, path), stage, &labels, None, &mut items)?;
            }
        }
    }
    if subset {
        let count = |split: usize| pools.iter().map(|pool| pool[split].len()).sum();
        warn_counts(count(0), count(1));
        let keep = select(pools, classes, options.per_class, &words);
        fs::create_dir(stage.join("images"))?;
        for (split, path, reader) in shards {
            write_shard(
                &reader,
                (split, path),
                stage,
                &labels,
                Some(&keep),
                &mut items,
            )?;
        }
        let selected: usize = keep.iter().flatten().map(HashSet::len).sum();
        if items.len() != selected {
            return Err(format!("wrote {} images but selected {selected}", items.len()).into());
        }
    }
    items.sort_unstable_by(|left, right| left.item_id.cmp(&right.item_id));
    sidecars(stage, options, classes, seed.as_deref(), items)?;
    if images.is_symlink() {
        fs::remove_file(&images)?;
    } else if options.force && images.exists() {
        fs::remove_dir_all(&images)?;
    } else if images.exists() {
        fs::remove_dir(&images)?;
    }
    for entry in stage.read_dir()? {
        let entry = entry?;
        fs::rename(entry.path(), root.join(entry.file_name()))?;
    }
    Ok(root)
}

#[cfg(not(test))]
fn main() -> Result<()> {
    let args = Args::parse();
    let endpoint = env::var("HF_ENDPOINT").unwrap_or_else(|_| "https://huggingface.co".into());
    let repo = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."));
    println!("{}", fetch(&endpoint, &args.dest, &args, repo)?.display());
    Ok(())
}

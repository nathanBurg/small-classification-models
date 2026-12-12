//! Folder import for semantic segmentation. Paths are relative to the source root.

use super::*;
use png::{BitDepth, ColorType};
use scm_core::types::{SegmentationMaskFormat, SegmentationSpec};
use std::io::{self, BufReader, Read};

const IGNORE: u8 = 255;

pub(super) fn folder_required(path: &Path) -> CliError {
    invalid(format!("--task segmentation requires a folder with images/, masks/ and classes.json: {}", path.display())).with_hint("Pass the segmentation source directory")
}

pub(super) fn import(source: &str, src: &Path, dest: &Path, created_at: &str, columns: &JsonlColumns) -> Result<Report, CliError> {
    if !src.is_dir() {
        return Err(folder_required(src));
    }
    if columns.label.is_some() || columns.id.is_some() || columns.group.is_some() || columns.split.is_some() || columns.weight.is_some() || !columns.modalities.is_empty() {
        return Err(invalid("column mapping flags are only supported for JSONL and Parquet sources").with_hint("Remove the column mapping flags for folder import"));
    }
    require_type(src, true)?;
    reject_nested(src, dest).map_err(|err| err.with_hint("Pass an --out directory outside the source"))?;
    let root = fs::canonicalize(src).map_err(|err| problem(src, err))?;
    let class_map = read_classes(&root.join("classes.json"))?;
    let mut pairs = BTreeMap::new();
    for side in ["images", "masks"] {
        let dir = root.join(side);
        require_type(&dir, true)?;
        collect(&root, &dir, side == "masks", &mut pairs)?;
    }
    if pairs.is_empty() {
        return Err(problem(&root.join("images"), "no images found"));
    }
    let mut items = Vec::new();
    for (id, pair) in pairs {
        require_id(&id).map_err(|err| err.with_hint("Use a valid relative stem for the item ID"))?;
        for (paths, masks) in [(&pair.images, false), (&pair.masks, true)] {
            for rel in paths {
                let path = Path::new(rel);
                if !(has_extension(path, "png") || (!masks && (has_extension(path, "jpg") || has_extension(path, "jpeg")))) {
                    return Err(problem(&root.join(rel), "unsupported image extension; use PNG masks and JPG, JPEG or PNG images"));
                }
            }
        }
        let image = one_path(&id, pair.images)?;
        let mask = one_path(&id, pair.masks)?;
        let (image, mask) = match (image, mask) {
            (Some(image), Some(mask)) if relative_stem(&image) == relative_stem(&mask) => (image, mask),
            (Some(image), _) => {
                let stem = relative_stem(&image);
                return Err(problem(&root.join(&image), format!("image {id} has no mask masks/{stem}.png")));
            }
            (None, Some(mask)) => {
                return Err(problem(&root.join(&mask), format!("mask {id} has no image")));
            }
            (None, None) => unreachable!("pair has at least one path"),
        };
        let path = root.join(&image);
        let header = image_dimensions(&path).map_err(|err| problem(&path, err))?;
        check_mask(&root.join(&mask), &id, header, &class_map)?;
        let hash = |rel: &str| hash_content_file(&root, rel).map_err(|err| problem(&root.join(rel), err.message));
        items.push(Item {
            id,
            hash: hash(&image)?,
            label: hash(&mask)?,
            column: "image".into(),
            value: image,
            mask: Some(mask),
            ..Item::default()
        });
    }
    finish(
        source,
        dest,
        Loaded {
            items,
            modality: "image".into(),
            modalities: BTreeMap::from([("image".into(), "image".into())]),
            root,
            name: source_name(src),
            auto: false,
            task: "segmentation".into(),
            primary: "miou".into(),
            source_kind: "folder".into(),
            warnings: Vec::new(),
            group_alias: None,
            sdk_task: false,
            segmentation: Some(SegmentationSpec {
                class_map,
                ignore_index: Some(u32::from(IGNORE)),
                mask_format: SegmentationMaskFormat::PngIndexed,
            }),
        },
        created_at,
    )
}

fn problem(path: &Path, message: impl std::fmt::Display) -> CliError {
    invalid(format!("{}: {message}", path.display())).with_hint("Check the segmentation images/, masks/ and classes.json")
}

fn require_type(path: &Path, directory: bool) -> Result<(), CliError> {
    let kind = fs::symlink_metadata(path).map_err(|err| problem(path, err))?.file_type();
    if kind.is_symlink() {
        return Err(problem(path, "refusing symlink"));
    }
    if (directory && !kind.is_dir()) || (!directory && !kind.is_file()) {
        return Err(problem(path, if directory { "expected a directory" } else { "expected a file" }));
    }
    Ok(())
}

fn read_classes(path: &Path) -> Result<BTreeMap<u32, String>, CliError> {
    require_type(path, false)?;
    let bytes = fs::read(path).map_err(|err| problem(path, err))?;
    let classes: Map<String, Value> = serde_json::from_slice(&bytes).map_err(|err| problem(path, format!("expected a JSON object of class names: {err}")))?;
    let mut map = BTreeMap::new();
    for (key, value) in classes {
        let index = key
            .parse::<u32>()
            .ok()
            .filter(|_| key.bytes().all(|b| b.is_ascii_digit()))
            .ok_or_else(|| problem(path, format!("class index {key:?} must be a decimal u32")))?;
        let name = value.as_str().ok_or_else(|| problem(path, format!("class {key:?} must have a string name")))?;
        if map.insert(index, name.to_owned()).is_some() {
            return Err(problem(path, format!("duplicate class index {index}")));
        }
    }
    validate_classes(path, &map, u32::from(IGNORE))?;
    Ok(map)
}

pub(super) fn validate_spec(spec: &DatasetSpec, dir: &Path) -> Result<(), CliError> {
    let path = dir.join("dataset.json");
    let mask = spec.task.segmentation.as_ref().ok_or_else(|| problem(&path, "missing segmentation specification"))?;
    validate_classes(&path, &mask.class_map, mask.ignore_index.unwrap_or(u32::from(IGNORE)))
}

fn validate_classes(path: &Path, map: &BTreeMap<u32, String>, ignore: u32) -> Result<(), CliError> {
    if map.is_empty() {
        return Err(problem(path, "class map is empty"));
    }
    let mut names = HashSet::new();
    for (&index, name) in map {
        if index > u32::from(u8::MAX) || index == ignore {
            return Err(problem(path, format!("invalid class index {index}; expected an 8-bit index other than ignore_index {ignore}")));
        }
        let what = format!("class {index} name");
        validate_label(name, &what).and_then(|_| reject_non_nfc(name, &what)).map_err(|err| problem(path, err.message))?;
        if !names.insert(name) {
            return Err(problem(path, format!("duplicate class name {name:?}")));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Pair {
    images: Vec<String>,
    masks: Vec<String>,
}

fn collect(root: &Path, dir: &Path, masks: bool, pairs: &mut BTreeMap<String, Pair>) -> Result<(), CliError> {
    let mut paths = fs::read_dir(dir)
        .and_then(|entries| entries.map(|entry| entry.map(|entry| entry.path())).collect::<io::Result<Vec<_>>>())
        .map_err(|err| problem(dir, err))?;
    paths.sort_unstable();
    for path in paths {
        let kind = fs::symlink_metadata(&path).map_err(|err| problem(&path, err))?.file_type();
        if kind.is_symlink() {
            return Err(problem(&path, "refusing symlink"));
        }
        if kind.is_dir() {
            collect(root, &path, masks, pairs)?;
            continue;
        }
        if file_kind(&path) != Some("image") {
            continue;
        }
        if !kind.is_file() {
            return Err(problem(&path, "expected a file"));
        }
        let relative = path.strip_prefix(root).expect("inside source");
        let rel = disk_path(relative).map_err(|err| problem(&path, err.message))?;
        let pair = pairs.entry(relative_stem(&rel).nfc().collect()).or_default();
        if masks {
            pair.masks.push(rel);
        } else {
            pair.images.push(rel);
        }
    }
    Ok(())
}

fn relative_stem(path: &str) -> &str {
    let (_, relative) = path.split_once('/').expect("path starts with images/ or masks/");
    relative.rsplit_once('.').expect("image path has an extension").0
}

fn one_path(id: &str, paths: Vec<String>) -> Result<Option<String>, CliError> {
    if let [first, second, ..] = paths.as_slice() {
        let err = if relative_stem(first) == relative_stem(second) {
            invalid(format!("duplicate stem {id:?}: {first} and {second}"))
        } else {
            nfc_collision(id, first, second)
        };
        return Err(err.with_hint("Keep one image and one mask per relative stem"));
    }
    Ok(paths.into_iter().next())
}

fn check_mask(path: &Path, id: &str, expected: (u32, u32), classes: &BTreeMap<u32, String>) -> Result<(), CliError> {
    let file = fs::File::open(path).map_err(|err| problem(path, err))?;
    let png_error = |err| problem(path, format!("item {id} has an invalid PNG mask: {err}"));
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::IDENTITY);
    let header = decoder.read_header_info().map_err(png_error)?;
    if header.bit_depth != BitDepth::Eight || !matches!(header.color_type, ColorType::Indexed | ColorType::Grayscale) {
        return Err(problem(path, format!("item {id} mask must be an 8-bit Indexed or Grayscale PNG")));
    }
    if (header.width, header.height) != expected {
        return Err(problem(
            path,
            format!("item {id} mask size {}x{} does not match image size {}x{}", header.width, header.height, expected.0, expected.1),
        ));
    }
    let mut reader = decoder.read_info().map_err(png_error)?;
    if reader.info().animation_control.is_some() {
        return Err(problem(path, format!("item {id} mask must be a single PNG image")));
    }
    let mut invalid_values = [0u64; 256];
    while let Some(row) = reader.next_row().map_err(png_error)? {
        for &value in row.data() {
            if value != IGNORE && !classes.contains_key(&u32::from(value)) {
                invalid_values[usize::from(value)] += 1;
            }
        }
    }
    reader.finish().map_err(png_error)?;
    let count: u64 = invalid_values.iter().sum();
    if count > 0 {
        let values: Vec<_> = invalid_values.iter().enumerate().filter_map(|(value, &count)| (count > 0).then_some(value)).take(5).collect();
        return Err(problem(path, format!("item {id} mask has {count} pixels with unknown class indices (first five: {values:?})")));
    }
    Ok(())
}

fn image_dimensions(path: &Path) -> io::Result<(u32, u32)> {
    let mut input = BufReader::new(fs::File::open(path)?);
    if has_extension(path, "png") {
        png_dimensions(&mut input)
    } else {
        jpeg_dimensions(&mut input).map_err(|_| bad_header("JPEG"))
    }
}

fn bad_header(kind: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("invalid {kind} image header"))
}

fn png_dimensions(input: &mut impl Read) -> io::Result<(u32, u32)> {
    let mut header = [0; 33];
    input.read_exact(&mut header).map_err(|_| bad_header("PNG"))?;
    let width = u32::from_be_bytes(header[16..20].try_into().unwrap());
    let height = u32::from_be_bytes(header[20..24].try_into().unwrap());
    let depth = header[24];
    let valid_depth = match header[25] {
        0 => matches!(depth, 1 | 2 | 4 | 8 | 16),
        3 => matches!(depth, 1 | 2 | 4 | 8),
        2 | 4 | 6 => matches!(depth, 8 | 16),
        _ => false,
    };
    // PNG uses the reflected CRC-32 polynomial over the chunk name and data.
    let mut crc = u32::MAX;
    for &byte in &header[12..29] {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 * (crc & 1));
        }
    }
    if &header[..16] != b"\x89PNG\r\n\x1a\n\0\0\0\x0dIHDR"
        || !(1..=i32::MAX as u32).contains(&width)
        || !(1..=i32::MAX as u32).contains(&height)
        || !valid_depth
        || header[26] != 0
        || header[27] != 0
        || header[28] > 1
        || (!crc).to_be_bytes() != header[29..]
    {
        return Err(bad_header("PNG"));
    }
    Ok((width, height))
}

fn jpeg_dimensions(input: &mut impl Read) -> io::Result<(u32, u32)> {
    let mut signature = [0; 2];
    input.read_exact(&mut signature)?;
    if signature != [0xff, 0xd8] {
        return Err(bad_header("JPEG"));
    }
    let byte = |input: &mut dyn Read| {
        let mut byte = [0];
        input.read_exact(&mut byte)?;
        Ok::<_, io::Error>(byte[0])
    };
    loop {
        if byte(input)? != 0xff {
            return Err(bad_header("JPEG"));
        }
        let mut marker = byte(input)?;
        while marker == 0xff {
            marker = byte(input)?;
        }
        if marker == 0x01 {
            // TEM is a standalone marker.
            continue;
        }
        if !(0xc0..=0xfe).contains(&marker) || matches!(marker, 0xd0..=0xda) {
            return Err(bad_header("JPEG"));
        }
        let mut len = [0; 2];
        input.read_exact(&mut len)?;
        let len = u16::from_be_bytes(len).checked_sub(2).ok_or_else(|| bad_header("JPEG"))?;
        let mut segment = input.take(u64::from(len));
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            let mut sof = [0; 6];
            segment.read_exact(&mut sof)?;
            let height = u16::from_be_bytes([sof[1], sof[2]]);
            let width = u16::from_be_bytes([sof[3], sof[4]]);
            if !(2..=16).contains(&sof[0])
                || (marker == 0xc0 && sof[0] != 8)
                || width == 0
                || height == 0
                || sof[5] == 0
                || len != 6 + 3 * u16::from(sof[5])
                || io::copy(&mut segment, &mut io::sink())? != u64::from(len - 6)
            {
                return Err(bad_header("JPEG"));
            }
            return Ok((u32::from(width), u32::from(height)));
        }
        if io::copy(&mut segment, &mut io::sink())? != u64::from(len) {
            return Err(bad_header("JPEG"));
        }
    }
}

//! Loader of the oracle fixtures under `tests/fixtures/`.
//!
//! The fixtures are not part of the package published on crates.io, so the
//! oracle tests must run without them. The rule, also documented in
//! `tests/fixtures/README.md`:
//!
//! - the directory `tests/fixtures/` is absent altogether: [`load`] and
//!   [`manifest`] print a notice and return `None`, and the test skips;
//! - the same with `MXPFIT_REQUIRE_FIXTURES=1` in the environment: they
//!   panic. CI sets the variable, so that nothing is skipped silently there;
//! - the directory exists and a fixture is missing or malformed: they panic,
//!   whatever the environment.
//!
//! An oracle test therefore starts with
//!
//! ```ignore
//! let Some(fixture) = fixtures::load("kernel/jacobi_svd_random_f64.json") else {
//!     return;
//! };
//! ```

use std::fs;
use std::path::{Path, PathBuf};

use num_complex::Complex;
use serde_json::Value;

/// Environment variable that turns the absence of the fixtures into an error.
const REQUIRE_FIXTURES: &str = "MXPFIT_REQUIRE_FIXTURES";

/// The only version of the fixture format the loader understands.
const SCHEMA_VERSION: u64 = 1;

/// One fixture: the inputs of a case and what the oracle produced for them.
///
/// The format is described in `tests/fixtures/README.md`. Numbers are read
/// from the sections with [`real`] and [`complex`].
#[derive(Debug)]
pub(crate) struct Fixture {
    /// `"kernel"` or `"end_to_end"`.
    pub(crate) layer: String,
    /// Name of the case, without the scalar suffix.
    pub(crate) case: String,
    /// `"f32"`, `"c32"`, `"f64"` or `"c64"`.
    pub(crate) scalar: String,
    /// Every input of the case.
    pub(crate) input: Value,
    /// What the port is compared against.
    pub(crate) output: Value,
    /// Figures on the quality of the oracle's own result; not comparison
    /// targets. `Value::Null` when the fixture has none.
    pub(crate) diagnostics: Value,
}

/// Loads the fixture `name`, given relative to `tests/fixtures/` as in
/// `MANIFEST`, or returns `None` when the test has to skip.
pub(crate) fn load(name: &str) -> Option<Fixture> {
    let dir = fixtures_dir()?;
    Some(load_from(&dir, name).unwrap_or_else(|message| panic!("{message}")))
}

/// The names listed in `tests/fixtures/MANIFEST`, or `None` when the test has
/// to skip.
pub(crate) fn manifest() -> Option<Vec<String>> {
    let dir = fixtures_dir()?;
    let path = dir.join("MANIFEST");
    let text = fs::read_to_string(&path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    Some(text.lines().map(str::to_owned).collect())
}

/// The text of the file `name` under `tests/fixtures/` that is not a JSON
/// fixture (the reference quotients of the complex division), or `None` when
/// the test has to skip.
pub(crate) fn read_text(name: &str) -> Option<String> {
    let path = fixtures_dir()?.join(name);
    Some(
        fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display())),
    )
}

/// A real number of a fixture; `None` for `null`, which stands for a value
/// the oracle left non-finite.
pub(crate) fn real(value: &Value) -> Option<f64> {
    match value {
        Value::Null => None,
        Value::Number(number) => number.as_f64(),
        other => panic!("expected a real number or null, found {other}"),
    }
}

/// A complex number of a fixture, stored as `[re, im]`; `None` for `null`.
pub(crate) fn complex(value: &Value) -> Option<Complex<f64>> {
    match value {
        Value::Null => None,
        Value::Array(parts) if parts.len() == 2 => {
            Some(Complex::new(real(&parts[0])?, real(&parts[1])?))
        }
        other => panic!("expected a complex number [re, im] or null, found {other}"),
    }
}

/// The fixture directory of the repository, or `None` when the test has to
/// skip.
fn fixtures_dir() -> Option<PathBuf> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let require = std::env::var_os(REQUIRE_FIXTURES).is_some_and(|value| value == "1");
    locate(&dir, require)
}

/// Applies the skip rule to the fixture directory `dir`.
fn locate(dir: &Path, require: bool) -> Option<PathBuf> {
    if dir.is_dir() {
        return Some(dir.to_path_buf());
    }
    if require {
        panic!(
            "the fixture directory {} is absent and {REQUIRE_FIXTURES}=1 is set",
            dir.display()
        );
    }
    eprintln!(
        "notice: the fixture directory {} is absent, the oracle test is skipped",
        dir.display()
    );
    None
}

/// Reads and checks the fixture `name` of the directory `dir`.
fn load_from(dir: &Path, name: &str) -> Result<Fixture, String> {
    let path = dir.join(name);
    let text = fs::read_to_string(&path)
        .map_err(|error| format!("cannot read the fixture {}: {error}", path.display()))?;
    let malformed = |what: &str| format!("malformed fixture {}: {what}", path.display());

    let mut root: Value =
        serde_json::from_str(&text).map_err(|error| malformed(&error.to_string()))?;
    if root["schema_version"].as_u64() != Some(SCHEMA_VERSION) {
        return Err(malformed("unknown schema_version"));
    }
    let string = |key: &str| {
        root[key]
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| malformed(&format!("`{key}` is not a string")))
    };
    let (layer, case, scalar) = (string("layer")?, string("case")?, string("scalar")?);
    if name != format!("{layer}/{case}_{scalar}.json") {
        return Err(malformed(
            "layer, case and scalar do not match the file name",
        ));
    }
    for section in ["input", "output"] {
        if !root[section].is_object() {
            return Err(malformed(&format!("`{section}` is not an object")));
        }
    }

    Ok(Fixture {
        layer,
        case,
        scalar,
        input: root["input"].take(),
        output: root["output"].take(),
        diagnostics: root["diagnostics"].take(),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// The names of the `.json` files under `dir`, relative to it.
    fn fixtures_on_disk(dir: &Path) -> BTreeSet<String> {
        let mut names = BTreeSet::new();
        for layer in fs::read_dir(dir).unwrap() {
            let layer = layer.unwrap();
            if !layer.file_type().unwrap().is_dir() {
                continue;
            }
            let layer_name = layer.file_name().into_string().unwrap();
            for file in fs::read_dir(layer.path()).unwrap() {
                let file_name = file.unwrap().file_name().into_string().unwrap();
                if file_name.ends_with(".json") {
                    names.insert(format!("{layer_name}/{file_name}"));
                }
            }
        }
        names
    }

    #[test]
    fn an_absent_fixture_directory_is_skipped() {
        assert_eq!(locate(Path::new("/nonexistent/fixtures"), false), None);
    }

    #[test]
    #[should_panic(expected = "MXPFIT_REQUIRE_FIXTURES=1")]
    fn an_absent_fixture_directory_is_an_error_when_fixtures_are_required() {
        locate(Path::new("/nonexistent/fixtures"), true);
    }

    #[test]
    fn a_fixture_is_loaded_with_its_sections() {
        let Some(fixture) = load("kernel/quasi_cauchy_rrd_random_c32.json") else {
            return;
        };

        assert_eq!(fixture.layer, "kernel");
        assert_eq!(fixture.case, "quasi_cauchy_rrd_random");
        assert_eq!(fixture.scalar, "c32");
        assert_eq!(real(&fixture.input["threshold"]), Some(1.19209278e-15));
        assert_eq!(
            complex(&fixture.input["a"][0]),
            Some(Complex::new(-1.9376781, -1.20471263))
        );
        assert_eq!(fixture.output["rank"], 44);
        assert!(fixture.diagnostics.is_object());
    }

    #[test]
    fn null_stands_for_a_non_finite_value() {
        let Some(fixture) = load("kernel/vandermonde_least_squares_clustered_c32.json") else {
            return;
        };

        assert_eq!(real(&fixture.diagnostics["cgls_error"]), None);
        assert_eq!(complex(&fixture.output["cgls_weights"]), None);
    }

    #[test]
    fn a_missing_fixture_is_an_error_when_the_directory_exists() {
        let Some(dir) = fixtures_dir() else {
            return;
        };

        let error = load_from(&dir, "kernel/no_such_case_f64.json").unwrap_err();

        assert!(error.starts_with("cannot read the fixture"), "{error}");
    }

    #[test]
    fn a_file_that_is_not_a_fixture_is_an_error() {
        let Some(dir) = fixtures_dir() else {
            return;
        };

        let error = load_from(&dir, "README.md").unwrap_err();

        assert!(error.starts_with("malformed fixture"), "{error}");
    }

    #[test]
    fn the_manifest_lists_exactly_the_fixtures_and_each_of_them_parses() {
        let Some(listed) = manifest() else {
            return;
        };
        let dir = fixtures_dir().unwrap();

        assert!(!listed.is_empty());
        for name in &listed {
            if let Err(message) = load_from(&dir, name) {
                panic!("{message}");
            }
        }
        let listed: BTreeSet<String> = listed.into_iter().collect();
        assert_eq!(listed, fixtures_on_disk(&dir));
    }
}

//! A compositor keybinding for `whisrs toggle`: which compositor runs, whether
//! its config binds whisrs already, and appending a binding to it. Hyprland and
//! Sway are written to; any other compositor is named, for the user to bind.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

/// The compositor or desktop the session runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Compositor {
    Hyprland,
    Sway,
    Gnome,
    /// Another one, as `XDG_CURRENT_DESKTOP` names it (lower case): `kde`,
    /// `i3`, `niri`.
    Other(String),
}

impl Compositor {
    pub fn name(&self) -> &str {
        match self {
            Compositor::Hyprland => "Hyprland",
            Compositor::Sway => "Sway",
            Compositor::Gnome => "GNOME",
            Compositor::Other(name) => name,
        }
    }
}

/// Which compositor runs, from the process environment.
pub fn detect() -> Option<Compositor> {
    detect_from(|key| std::env::var(key).ok())
}

/// [`detect`] from `env`.
pub fn detect_from(env: impl Fn(&str) -> Option<String>) -> Option<Compositor> {
    // HYPRLAND_INSTANCE_SIGNATURE first: the most specific.
    if env("HYPRLAND_INSTANCE_SIGNATURE").is_some() {
        return Some(Compositor::Hyprland);
    }
    if env("SWAYSOCK").is_some() {
        return Some(Compositor::Sway);
    }
    let lower = env("XDG_CURRENT_DESKTOP")?.to_lowercase();
    Some(if lower.contains("hyprland") {
        Compositor::Hyprland
    } else if lower.contains("sway") {
        Compositor::Sway
    } else if lower.contains("gnome") {
        Compositor::Gnome
    } else if lower.contains("kde") || lower.contains("plasma") {
        Compositor::Other("kde".to_string())
    } else if lower.contains("i3") {
        Compositor::Other("i3".to_string())
    } else {
        Compositor::Other(lower)
    })
}

/// Whether the compositor's config binds `whisrs toggle`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Binding {
    /// The file at the path has a `whisrs toggle` binding.
    Bound(PathBuf),
    /// The file at the path has none: [`append`] adds one.
    Unbound(PathBuf),
    /// There is no config file at the path.
    NoFile(PathBuf),
}

/// The config file whisrs writes a binding to, under `config_dir`
/// (`~/.config`); `None` for a compositor it does not write to.
pub fn config_file(compositor: &Compositor, config_dir: &Path) -> Option<PathBuf> {
    match compositor {
        Compositor::Hyprland => Some(config_dir.join("hypr/hyprland.conf")),
        Compositor::Sway => Some(config_dir.join("sway/config")),
        Compositor::Other(name) if name == "niri" => Some(config_dir.join("niri/config.kdl")),
        _ => None,
    }
}

/// Whether `compositor`'s config under `config_dir` binds whisrs; `None` for
/// a compositor whisrs does not write to. Configs that pull other files in
/// (niri's `include`, Hyprland's `source`) are followed: the binding may
/// live in any of them.
pub fn status(compositor: &Compositor, config_dir: &Path) -> Option<Binding> {
    let path = config_file(compositor, config_dir)?;
    Some(if bound_in(compositor, &path, 0) {
        Binding::Bound(path)
    } else if path.exists() {
        Binding::Unbound(path)
    } else {
        Binding::NoFile(path)
    })
}

/// Whether `path` or anything it includes binds whisrs, to `depth` includes
/// deep (a safety net against include loops).
fn bound_in(compositor: &Compositor, path: &Path, depth: usize) -> bool {
    if depth > 8 {
        return false;
    }
    let Ok(contents) = std::fs::read_to_string(path) else {
        return false;
    };
    if binding_in(compositor, &contents) {
        return true;
    }
    for included in include_targets(&contents) {
        if bound_in(
            compositor,
            &resolve_include(path.parent(), &included),
            depth + 1,
        ) {
            return true;
        }
    }
    false
}

/// Whether `contents` binds whisrs. Hyprland and Sway write
/// `exec whisrs toggle`, so the plain pair of words is theirs; niri quotes
/// the command (`spawn "whisrs" "toggle"`), so its lines are matched by
/// both words on one line, whatever the key they are bound to.
fn binding_in(compositor: &Compositor, contents: &str) -> bool {
    match compositor {
        Compositor::Other(name) if name == "niri" => contents
            .lines()
            .any(|line| line.contains("whisrs") && line.contains("toggle")),
        _ => contents.contains("whisrs toggle"),
    }
}

/// The files `contents` pulls in: niri's `include "path"` and Hyprland's
/// `source = path`.
fn include_targets(contents: &str) -> Vec<String> {
    contents
        .lines()
        .filter_map(|line| {
            let line = line.trim();
            let target = if let Some(rest) = line.strip_prefix("include ") {
                rest.trim().trim_matches('"').to_string()
            } else {
                let rest = line
                    .strip_prefix("source")?
                    .trim_start()
                    .strip_prefix('=')?;
                rest.trim().trim_matches('"').to_string()
            };
            (!target.is_empty()).then_some(target)
        })
        .collect()
}

/// Where an included path points: `~` as the home, a relative path against
/// the directory of the file that includes it.
fn resolve_include(parent: Option<&Path>, target: &str) -> PathBuf {
    let target = if let Some(rest) = target.strip_prefix("~/") {
        let Some(home) = dirs::home_dir() else {
            return PathBuf::from(target);
        };
        home.join(rest)
    } else {
        PathBuf::from(target)
    };
    if target.is_absolute() {
        target
    } else {
        parent.unwrap_or(Path::new(".")).join(target)
    }
}

/// The keys the binding uses, as people say them.
pub fn keys(compositor: &Compositor) -> &'static str {
    match compositor {
        Compositor::Sway => "Mod+W",
        _ => "Super+W",
    }
}

/// The binding for `compositor`, running `whisrs`. niri's is a whole
/// `binds` section: its config merges several of them.
pub fn line(compositor: &Compositor, whisrs: &str) -> Option<String> {
    match compositor {
        Compositor::Hyprland => Some(format!("bind = $mainMod, W, exec, {whisrs} toggle")),
        Compositor::Sway => Some(format!("bindsym $mod+w exec {whisrs} toggle")),
        Compositor::Other(name) if name == "niri" => Some(format!(
            "binds {{\n    Mod+W {{ spawn \"{whisrs}\" \"toggle\"; }}\n}}"
        )),
        _ => None,
    }
}

/// Append the binding for `compositor`, running `whisrs`, to `path`; the
/// file. A file that binds `whisrs toggle` already is left as it is, so a
/// second press, or a binding added meanwhile, writes nothing. Hyprland
/// reads it on `hyprctl reload`, Sway on its own reload: neither picks it
/// up by itself.
pub fn append(compositor: &Compositor, path: &Path, whisrs: &str) -> Result<PathBuf> {
    let line = line(compositor, whisrs).with_context(|| {
        format!(
            "whisrs does not write {}'s config: bind whisrs toggle there yourself",
            compositor.name()
        )
    })?;
    let contents = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    if bound_in(compositor, path, 0) {
        return Ok(path.to_path_buf());
    }
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(path)
        .with_context(|| format!("failed to open {}", path.display()))?;
    file.write_all(format!("\n# whisrs: voice-to-text dictation\n{line}\n").as_bytes())
        .with_context(|| format!("failed to write to {}", path.display()))?;
    Ok(path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn detect(pairs: &[(&str, &str)]) -> Option<Compositor> {
        detect_from(|key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.to_string())
        })
    }

    #[test]
    fn the_compositor_comes_from_the_session() {
        assert_eq!(
            detect(&[("HYPRLAND_INSTANCE_SIGNATURE", "x"), ("SWAYSOCK", "y")]),
            Some(Compositor::Hyprland)
        );
        assert_eq!(detect(&[("SWAYSOCK", "/run/sway")]), Some(Compositor::Sway));
        assert_eq!(
            detect(&[("XDG_CURRENT_DESKTOP", "ubuntu:GNOME")]),
            Some(Compositor::Gnome)
        );
        assert_eq!(
            detect(&[("XDG_CURRENT_DESKTOP", "KDE")]),
            Some(Compositor::Other("kde".into()))
        );
        assert_eq!(
            detect(&[("XDG_CURRENT_DESKTOP", "niri")]),
            Some(Compositor::Other("niri".into()))
        );
        assert_eq!(detect(&[]), None);
    }

    #[test]
    fn a_binding_is_found_appended_once_and_named() {
        let dir = tempfile::tempdir().unwrap();
        let hypr = Compositor::Hyprland;
        let conf = dir.path().join("hypr/hyprland.conf");
        assert_eq!(
            status(&hypr, dir.path()),
            Some(Binding::NoFile(conf.clone()))
        );
        std::fs::create_dir_all(conf.parent().unwrap()).unwrap();
        std::fs::write(&conf, "$mainMod = SUPER\n").unwrap();
        assert_eq!(
            status(&hypr, dir.path()),
            Some(Binding::Unbound(conf.clone()))
        );
        assert_eq!(append(&hypr, &conf, "/usr/bin/whisrs").unwrap(), conf);
        let text = std::fs::read_to_string(&conf).unwrap();
        assert!(text.starts_with("$mainMod = SUPER\n"));
        assert!(text.ends_with("bind = $mainMod, W, exec, /usr/bin/whisrs toggle\n"));
        assert!(!text.contains(['\u{2013}', '\u{2014}']));
        assert_eq!(
            status(&hypr, dir.path()),
            Some(Binding::Bound(conf.clone()))
        );
        // Bound already: a second append writes nothing.
        append(&hypr, &conf, "/usr/bin/whisrs").unwrap();
        assert_eq!(std::fs::read_to_string(&conf).unwrap(), text);

        let sway = dir.path().join("sway/config");
        std::fs::create_dir_all(sway.parent().unwrap()).unwrap();
        std::fs::write(&sway, "").unwrap();
        append(&Compositor::Sway, &sway, "whisrs").unwrap();
        assert!(std::fs::read_to_string(&sway)
            .unwrap()
            .contains("bindsym $mod+w exec whisrs toggle"));

        // Nothing to write for another compositor, and no file is made.
        let kde = Compositor::Other("kde".into());
        assert_eq!(status(&kde, dir.path()), None);
        assert!(append(&kde, &dir.path().join("kde"), "whisrs").is_err());
        assert!(append(&hypr, &dir.path().join("none.conf"), "whisrs").is_err());
        assert!(!dir.path().join("none.conf").exists());
    }

    /// niri: the config is found, a binding in an included file counts,
    /// and appending writes a `binds` section the checker then sees.
    #[test]
    fn a_niri_binding_is_found_through_includes_and_appended_once() {
        let dir = tempfile::tempdir().unwrap();
        let niri = Compositor::Other("niri".into());
        let conf = dir.path().join("niri/config.kdl");
        let binds = dir.path().join("niri/binds.kdl");
        assert_eq!(
            status(&niri, dir.path()),
            Some(Binding::NoFile(conf.clone()))
        );
        std::fs::create_dir_all(conf.parent().unwrap()).unwrap();
        std::fs::write(&conf, "include \"binds.kdl\"\n").unwrap();
        // The include pulls a file that binds whisrs its own way.
        std::fs::write(
            &binds,
            "binds {\n    Alt_R { spawn \"whisrs\" \"toggle\"; }\n}\n",
        )
        .unwrap();
        assert_eq!(
            status(&niri, dir.path()),
            Some(Binding::Bound(conf.clone()))
        );
        // Bound through the include: an append writes nothing.
        append(&niri, &conf, "whisrs").unwrap();
        assert_eq!(
            std::fs::read_to_string(&conf).unwrap(),
            "include \"binds.kdl\"\n"
        );

        // No binding anywhere: the appended binds section is found after.
        std::fs::write(&binds, "binds {\n    Mod+T { spawn \"foot\"; }\n}\n").unwrap();
        assert_eq!(
            status(&niri, dir.path()),
            Some(Binding::Unbound(conf.clone()))
        );
        append(&niri, &conf, "whisrs").unwrap();
        assert!(std::fs::read_to_string(&conf).unwrap().contains("binds {"));
        assert_eq!(
            status(&niri, dir.path()),
            Some(Binding::Bound(conf.clone()))
        );
    }

    /// Hyprland's `source =` is followed the same way.
    #[test]
    fn a_hyprland_source_is_followed() {
        let dir = tempfile::tempdir().unwrap();
        let hypr = Compositor::Hyprland;
        let conf = dir.path().join("hypr/hyprland.conf");
        std::fs::create_dir_all(conf.parent().unwrap()).unwrap();
        std::fs::write(&conf, "source = ./binds.conf\n").unwrap();
        std::fs::write(
            dir.path().join("hypr/binds.conf"),
            "bind = SUPER, W, exec, whisrs toggle\n",
        )
        .unwrap();
        assert_eq!(
            status(&hypr, dir.path()),
            Some(Binding::Bound(conf.clone()))
        );
    }
}

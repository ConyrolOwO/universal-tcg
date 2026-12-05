-- This script runs after the caller has migrated games, cards, logical faces,
-- and revisions. All V1 data is read from the read-only legacy attachment.

INSERT INTO main.card_sets (
    set_id, game_id, code, name, source_set_id, set_type, extension_json
)
SELECT set_id, game_id, code, name, source_set_id, set_type, extension_json
FROM legacy.card_sets
ORDER BY set_id;

INSERT INTO main.set_releases (set_id, language, release_date, precision)
SELECT set_id, language, release_date, precision
FROM legacy.set_releases
ORDER BY set_id, language;

INSERT INTO main.card_set_memberships (card_key, set_id, position)
SELECT c.card_key, m.set_id, m.position
FROM legacy.card_set_memberships AS m
LEFT JOIN main.cards AS c USING (card_id)
ORDER BY c.card_key, m.set_id;

INSERT INTO main.card_traits (card_key, kind, position, value, category)
SELECT c.card_key, t.kind, t.position, t.value, t.category
FROM legacy.card_traits AS t
LEFT JOIN main.cards AS c USING (card_id)
ORDER BY c.card_key, t.kind, t.position;

INSERT INTO main.keywords (keyword_id, game_id, name, extension_json)
SELECT keyword_id, game_id, name, extension_json
FROM legacy.keywords
ORDER BY keyword_id;

INSERT INTO main.card_keywords (
    card_key, keyword_id, position, source_listed, is_cost_keyword, is_card_modifier, occurrences_json
)
SELECT c.card_key, k.keyword_id, k.position, k.source_listed, k.is_cost_keyword, k.is_card_modifier,
       k.occurrences_json
FROM legacy.card_keywords AS k
LEFT JOIN main.cards AS c USING (card_id)
ORDER BY c.card_key, k.keyword_id;

INSERT INTO main.printings (
    printing_id, game_id, set_id, source_printing_id, code, short_code, language, rarity,
    art_variant, finish, is_signed, is_overnumbered, extension_json
)
SELECT printing_id, game_id, set_id, source_printing_id, code, short_code, language, rarity,
       art_variant, finish, is_signed, is_overnumbered, extension_json
FROM legacy.printings
ORDER BY printing_id;

-- Link a sole face or a unique exact same-card name match. For repeated names,
-- the V1 generic writer linked details.faces[position] by its source ordinal.
-- Confirm that source entry and name before using the ordinal to resolve a tie.
WITH sole_faces AS (
    SELECT card_key, min(face_index) AS face_index
    FROM main.card_faces
    GROUP BY card_key
    HAVING count(*) = 1
), unique_names AS (
    SELECT card_key, name, min(face_index) AS face_index
    FROM main.card_faces
    GROUP BY card_key, name
    HAVING count(*) = 1
), matched AS (
    SELECT f.*, c.card_key, p.game_id,
           coalesce(s.face_index, n.face_index,
               CASE WHEN ordinal.name = json_extract(src.extension_json, '$.details.faces[' || f.position || '].name')
                   THEN ordinal.face_index END) AS logical_face_index
    FROM legacy.printing_faces AS f
    LEFT JOIN main.printings AS p ON p.printing_id = f.printing_id
    LEFT JOIN main.cards AS c ON c.card_id = f.card_id
    LEFT JOIN sole_faces AS s ON s.card_key = c.card_key
    LEFT JOIN unique_names AS n ON n.card_key = c.card_key AND n.name = f.printed_name
    LEFT JOIN main.card_faces AS ordinal ON ordinal.card_key = c.card_key
        AND ordinal.face_index = f.position AND ordinal.name = f.printed_name
        AND s.face_index IS NULL AND n.face_index IS NULL
    LEFT JOIN legacy.cards AS src ON src.card_id = c.card_id AND ordinal.face_index IS NOT NULL
), resolved_text AS (
    SELECT p.*, CASE WHEN p.printed_rules_text IS NOT NULL AND p.printed_rules_text = f.rules_text
                    THEN 1 ELSE 0 END AS inherits_logical_rules
    FROM matched AS p
    LEFT JOIN main.v_card_faces AS f ON f.card_key = p.card_key AND f.face_index = p.logical_face_index
)
INSERT INTO main.printing_faces (
    printing_id, face, card_key, position, card_position, source_face_id, code, short_code,
    language, printed_name, printed_rules_text, printed_effect_text, artist, extension_json,
    game_id, logical_face_index, inherits_logical_rules
)
SELECT printing_id, face, card_key, position, card_position, source_face_id, code, short_code,
       language, printed_name, CASE WHEN inherits_logical_rules = 0 THEN printed_rules_text END,
       printed_effect_text, artist, extension_json, game_id, logical_face_index, inherits_logical_rules
FROM resolved_text
ORDER BY printing_id, face;

-- Derive sizes only when both canonical values exactly reproduce the V1 source.
WITH images AS (
    SELECT i.*, CASE WHEN i.provider = 'Scryfall' AND instr(i.url, '/large/') > 0
        AND i.thumbnail_url = replace(i.url, '/large/', '/small/')
        AND i.extension_json = json_object('sizes', json_object(
            'small', replace(i.url, '/large/', '/small/'),
            'normal', replace(i.url, '/large/', '/normal/'),
            'large', i.url
        )) THEN 1 ELSE 0 END AS derive_sizes
    FROM legacy.printing_images AS i
)
INSERT INTO main.printing_images (
    image_id, printing_face_key, kind, position, source_image_id, provider, url, relative_path,
    sha256, thumbnail_url_raw, extension_json_raw, derive_sizes
)
SELECT i.image_id, f.printing_face_key, i.kind, i.position, i.source_image_id, i.provider, i.url,
       i.relative_path, i.sha256, CASE WHEN i.derive_sizes = 0 THEN i.thumbnail_url END,
       CASE WHEN i.derive_sizes = 0 THEN i.extension_json END, i.derive_sizes
FROM images AS i
LEFT JOIN main.printing_faces AS f USING (printing_id, face)
ORDER BY i.image_id;

INSERT INTO main.rule_sources (source_id, game_id, source_key, source_kind)
SELECT source_id, game_id, source_key, source_kind
FROM legacy.rule_sources
ORDER BY source_id;

INSERT INTO main.rule_source_editions (
    edition_id, source_id, revision_sha256, title, url, locale, authority, version, published_on,
    effective_on, updated_on, archive_status, document_sha256, file_path, scope_json,
    extensions_json, is_registry, media_type, byte_count, game_id
)
SELECT e.edition_id, e.source_id, e.revision_sha256, e.title, e.url, e.locale, e.authority, e.version,
       e.published_on, e.effective_on, e.updated_on, e.archive_status, e.document_sha256, e.file_path,
       e.scope_json, e.extensions_json, e.is_registry, b.media_type, b.byte_count, s.game_id
FROM legacy.rule_source_editions AS e
LEFT JOIN legacy.rule_document_blobs AS b ON b.sha256 = e.document_sha256
LEFT JOIN main.rule_sources AS s ON s.source_id = e.source_id
ORDER BY e.edition_id;

INSERT INTO main.rule_entries (
    rule_revision_id, game_id, entry_type, rule_id, revision_sha256, source_id, source_url,
    published_on, effective_on, effective_through, applicable_from, summary, authority,
    verification, format_id, format_status, facts_json, scenario_json, expected_json, changes_json,
    card_patch_json, extensions_json, is_registry, registry_order
)
SELECT rule_revision_id, game_id, entry_type, rule_id, revision_sha256, source_id, source_url,
       published_on, effective_on, effective_through, applicable_from, summary, authority,
       verification, format_id, format_status, facts_json, scenario_json, expected_json, changes_json,
       card_patch_json, extensions_json, is_registry, registry_order
FROM legacy.rule_entries
ORDER BY rule_revision_id;

INSERT INTO main.rule_entry_cards (
    rule_revision_id, card_key, unresolved_source_card_key, link_kind, position
)
SELECT r.rule_revision_id, c.card_key, CASE WHEN r.card_id IS NULL THEN r.source_card_key END,
       r.link_kind, r.position
FROM legacy.rule_entry_cards AS r
LEFT JOIN main.cards AS c ON c.card_id = r.card_id
ORDER BY r.rule_revision_id, r.link_kind, c.card_key, r.source_card_key;

INSERT INTO main.rule_clause_refs (
    rule_revision_id, reference_kind, position, target_source_key, target_source_id, section_number
)
SELECT rule_revision_id, reference_kind, position, target_source_key, target_source_id, section_number
FROM legacy.rule_clause_refs
ORDER BY rule_revision_id, reference_kind, position;

INSERT INTO main.rule_scopes (rule_revision_id, dimension, scope_value, position)
SELECT rule_revision_id, dimension, scope_value, position
FROM legacy.rule_scopes
ORDER BY rule_revision_id, dimension, scope_value;

INSERT INTO main.rule_format_card_statuses (
    rule_revision_id, status, card_group, source_card_key, card_id, position
)
SELECT rule_revision_id, status, card_group, source_card_key, card_id, position
FROM legacy.rule_format_card_statuses
ORDER BY rule_revision_id, status, card_group, source_card_key;

INSERT INTO main.rule_keyword_references (
    edition_id, keyword_id, display_label, section_number, page, summary
)
SELECT edition_id, keyword_id, display_label, section_number, page, summary
FROM legacy.rule_keyword_references
ORDER BY edition_id, keyword_id;

INSERT INTO main.rule_snapshots (
    snapshot_id, game_id, as_of, region, format_id, event, is_current,
    manifest_json, format_selection_json, source_manifest_json
)
SELECT snapshot_id, game_id, as_of, region, format_id, event, is_current,
       manifest_json, format_selection_json, source_manifest_json
FROM legacy.rule_snapshots
ORDER BY snapshot_id;

INSERT INTO main.rule_snapshot_entries (snapshot_id, rule_revision_id, position, game_id)
SELECT e.snapshot_id, e.rule_revision_id, e.position, s.game_id
FROM legacy.rule_snapshot_entries AS e
LEFT JOIN main.rule_snapshots AS s ON s.snapshot_id = e.snapshot_id
ORDER BY e.snapshot_id, e.rule_revision_id;

INSERT INTO main.rule_snapshot_sources (snapshot_id, edition_id, position, game_id)
SELECT e.snapshot_id, e.edition_id, e.position, s.game_id
FROM legacy.rule_snapshot_sources AS e
LEFT JOIN main.rule_snapshots AS s ON s.snapshot_id = e.snapshot_id
ORDER BY e.snapshot_id, e.edition_id;

-- Preserve source status independently of the effective legality projection.
INSERT INTO main.snapshot_cards (
    snapshot_id, card_id, game_id, gameplay_sha256, editorial_sha256, legality_status,
    copy_limit, legacy_ban_status, legacy_release_status
)
SELECT c.snapshot_id, c.card_id, s.game_id, r.gameplay_sha256, r.editorial_sha256,
       CASE
           WHEN c.ban_status = 'banned' THEN 'banned'
           WHEN c.release_status = 'numbered_set_upcoming' THEN 'unreleased'
           WHEN c.ban_status = 'not_listed' AND c.release_status = 'numbered_set_released'
               THEN 'legal'
           ELSE 'unknown'
       END,
       CASE WHEN c.ban_status = 'banned' OR c.release_status = 'numbered_set_upcoming' THEN 0 END,
       c.ban_status, c.release_status
FROM legacy.snapshot_cards AS c
LEFT JOIN main.rule_snapshots AS s ON s.snapshot_id = c.snapshot_id
LEFT JOIN main.legacy_card_revision_map AS r ON r.legacy_revision_id = c.revision_id AND r.card_id = c.card_id
ORDER BY c.snapshot_id, c.card_id;

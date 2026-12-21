-- V2 authoritative catalog. The caller enables foreign keys and controls the transaction.

CREATE TABLE database_metadata (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL CHECK (json_valid(value_json))
) STRICT;

CREATE TABLE games (
    game_id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    source_json TEXT NOT NULL CHECK (json_valid(source_json))
) STRICT;

CREATE TABLE legacy_card_source_blocks (
    block_id INTEGER PRIMARY KEY,
    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
    content_zlib BLOB NOT NULL CHECK (length(content_zlib) > 0)
) STRICT;

CREATE TABLE cards (
    card_key INTEGER PRIMARY KEY,
    card_id TEXT NOT NULL UNIQUE,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    name TEXT NOT NULL,
    name_key TEXT NOT NULL,
    source_card_id TEXT,
    slug TEXT,
    layout TEXT NOT NULL CHECK (length(layout) > 0),
    rules_language TEXT,
    rules_reference_printing_id TEXT,
    rules_reference_face TEXT,
    base_rules_text TEXT,
    base_effect_text TEXT,
    gameplay_schema_ver TEXT NOT NULL CHECK (
        substr(gameplay_schema_ver, 1, length(game_id) + 7) = game_id || '.card.v' AND
        substr(gameplay_schema_ver, length(game_id) + 8) GLOB '[1-9]*' AND
        substr(gameplay_schema_ver, length(game_id) + 8) NOT GLOB '*[^0-9]*'
    ),
    gameplay_payload_json TEXT NOT NULL CHECK (
        json_valid(gameplay_payload_json) AND json_type(gameplay_payload_json) = 'object'
    ),
    legacy_source_block_id INTEGER REFERENCES legacy_card_source_blocks(block_id),
    legacy_source_offset INTEGER,
    legacy_source_size INTEGER,
    CHECK (
        (legacy_source_block_id IS NULL AND legacy_source_offset IS NULL AND legacy_source_size IS NULL)
        OR
        (legacy_source_block_id IS NOT NULL AND legacy_source_offset IS NOT NULL AND
         legacy_source_offset >= 0 AND legacy_source_size IS NOT NULL AND legacy_source_size > 0)
    ),
    UNIQUE (card_id, game_id),
    UNIQUE (card_key, game_id),
    FOREIGN KEY (rules_reference_printing_id, rules_reference_face, card_key)
        REFERENCES printing_faces(printing_id, face, card_key) DEFERRABLE INITIALLY DEFERRED,
    CHECK ((rules_reference_printing_id IS NULL) = (rules_reference_face IS NULL))
) STRICT;

CREATE INDEX cards_game_name ON cards(game_id, name_key);
CREATE INDEX cards_source_lookup ON cards(game_id, source_card_id);

-- A logical face belongs to a gameplay identity. Physical printing faces may refer to it.
CREATE TABLE card_faces (
    card_key INTEGER NOT NULL REFERENCES cards(card_key) ON DELETE CASCADE,
    face_index INTEGER NOT NULL CHECK (face_index >= 0),
    face_kind TEXT NOT NULL CHECK (length(face_kind) > 0),
    name TEXT NOT NULL,
    rules_text TEXT,
    inherits_base_rules INTEGER NOT NULL DEFAULT 0 CHECK (inherits_base_rules IN (0, 1)),
    CHECK (inherits_base_rules = 0 OR rules_text IS NULL),
    PRIMARY KEY (card_key, face_index)
) STRICT, WITHOUT ROWID;

CREATE VIEW v_card_faces AS
SELECT c.card_id, f.face_index, f.face_kind, f.name,
       CASE WHEN f.inherits_base_rules = 1 THEN c.base_rules_text ELSE f.rules_text END AS rules_text,
       f.card_key
FROM card_faces f JOIN cards c USING (card_key);

CREATE TABLE card_sets (
    set_id TEXT PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    code TEXT NOT NULL,
    name TEXT NOT NULL,
    source_set_id TEXT,
    set_type TEXT,
    extension_json TEXT NOT NULL CHECK (json_valid(extension_json)),
    UNIQUE (game_id, code),
    UNIQUE (set_id, game_id)
) STRICT;

CREATE TABLE set_releases (
    set_id TEXT NOT NULL REFERENCES card_sets(set_id),
    language TEXT NOT NULL,
    release_date TEXT,
    precision TEXT,
    PRIMARY KEY (set_id, language)
) STRICT, WITHOUT ROWID;

CREATE TABLE card_set_memberships (
    card_key INTEGER NOT NULL REFERENCES cards(card_key),
    set_id TEXT NOT NULL REFERENCES card_sets(set_id),
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (card_key, set_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX card_set_memberships_by_set ON card_set_memberships(set_id, card_key);

CREATE VIEW v_card_set_memberships AS
SELECT c.card_id, m.set_id, m.position
FROM card_set_memberships m JOIN cards c USING (card_key);

CREATE TABLE card_traits (
    card_key INTEGER NOT NULL REFERENCES cards(card_key),
    kind TEXT NOT NULL CHECK (kind IN ('type', 'supertype', 'domain', 'tag')),
    position INTEGER NOT NULL CHECK (position >= 0),
    value TEXT NOT NULL,
    category TEXT,
    PRIMARY KEY (card_key, kind, position)
) STRICT, WITHOUT ROWID;

CREATE INDEX card_traits_lookup ON card_traits(kind, value, card_key);

CREATE VIEW v_card_traits AS
SELECT c.card_id, t.kind, t.position, t.value, t.category
FROM card_traits t JOIN cards c USING (card_key);

CREATE TABLE keywords (
    keyword_id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    name TEXT NOT NULL,
    extension_json TEXT NOT NULL CHECK (json_valid(extension_json)),
    UNIQUE (game_id, name)
) STRICT;

CREATE TABLE card_keywords (
    card_key INTEGER NOT NULL REFERENCES cards(card_key),
    keyword_id INTEGER NOT NULL REFERENCES keywords(keyword_id),
    position INTEGER NOT NULL CHECK (position >= 0),
    source_listed INTEGER CHECK (source_listed IN (0, 1)),
    is_cost_keyword INTEGER CHECK (is_cost_keyword IN (0, 1)),
    is_card_modifier INTEGER CHECK (is_card_modifier IN (0, 1)),
    occurrences_json TEXT NOT NULL CHECK (json_valid(occurrences_json)),
    PRIMARY KEY (card_key, keyword_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX card_keywords_lookup ON card_keywords(keyword_id, card_key);

CREATE VIEW v_card_keywords AS
SELECT c.card_id, k.keyword_id, k.position, k.source_listed, k.is_cost_keyword,
       k.is_card_modifier, k.occurrences_json
FROM card_keywords k JOIN cards c USING (card_key);

CREATE TABLE printings (
    printing_id TEXT PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    set_id TEXT,
    source_printing_id TEXT NOT NULL,
    code TEXT,
    short_code TEXT,
    language TEXT,
    rarity TEXT,
    art_variant TEXT,
    finish TEXT,
    is_signed INTEGER CHECK (is_signed IN (0, 1)),
    is_overnumbered INTEGER CHECK (is_overnumbered IN (0, 1)),
    extension_json TEXT NOT NULL CHECK (json_valid(extension_json)),
    FOREIGN KEY (set_id, game_id) REFERENCES card_sets(set_id, game_id),
    UNIQUE (game_id, source_printing_id),
    UNIQUE (printing_id, game_id)
) STRICT;

CREATE INDEX printings_set_code ON printings(set_id, code);

CREATE INDEX printings_game_code ON printings(game_id, code);

CREATE TABLE printing_faces (
    printing_face_key INTEGER PRIMARY KEY,
    printing_id TEXT NOT NULL,
    face TEXT NOT NULL,
    card_key INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    card_position INTEGER NOT NULL CHECK (card_position >= 0),
    source_face_id TEXT,
    code TEXT,
    short_code TEXT,
    language TEXT,
    printed_name TEXT,
    printed_rules_text TEXT,
    printed_effect_text TEXT,
    artist TEXT,
    extension_json TEXT NOT NULL CHECK (json_valid(extension_json)),
    game_id TEXT NOT NULL,
    logical_face_index INTEGER,
    inherits_logical_rules INTEGER NOT NULL DEFAULT 0 CHECK (inherits_logical_rules IN (0, 1)),
    CHECK (inherits_logical_rules = 0 OR (logical_face_index IS NOT NULL AND printed_rules_text IS NULL)),
    UNIQUE (printing_id, face),
    UNIQUE (printing_id, position),
    UNIQUE (printing_id, face, card_key),
    FOREIGN KEY (printing_id, game_id) REFERENCES printings(printing_id, game_id),
    FOREIGN KEY (card_key, game_id) REFERENCES cards(card_key, game_id),
    FOREIGN KEY (card_key, logical_face_index) REFERENCES card_faces(card_key, face_index)
) STRICT;

CREATE INDEX printing_faces_card ON printing_faces(card_key, card_position);

CREATE VIEW v_printing_faces AS
SELECT p.printing_id, p.face, c.card_id, p.position, p.card_position, p.source_face_id,
       p.code, p.short_code, p.language, p.printed_name,
       CASE WHEN p.inherits_logical_rules = 1 THEN f.rules_text ELSE p.printed_rules_text END AS printed_rules_text,
       p.printed_effect_text, p.artist, p.extension_json, p.game_id, p.logical_face_index,
       p.printing_face_key, p.card_key
FROM printing_faces p JOIN cards c USING (card_key)
LEFT JOIN v_card_faces f ON f.card_key = p.card_key AND f.face_index = p.logical_face_index;

-- Materialize inherited print text before a source rule changes.
CREATE TRIGGER printing_faces_preserve_rules_on_logical_update
BEFORE UPDATE OF rules_text, inherits_base_rules ON card_faces
WHEN OLD.rules_text IS NOT NEW.rules_text OR OLD.inherits_base_rules IS NOT NEW.inherits_base_rules
BEGIN
    UPDATE printing_faces
    SET printed_rules_text = (
            SELECT rules_text FROM v_card_faces WHERE card_key = OLD.card_key AND face_index = OLD.face_index
        ),
        inherits_logical_rules = 0
    WHERE card_key = OLD.card_key AND logical_face_index = OLD.face_index AND inherits_logical_rules = 1;
END;

CREATE TRIGGER printing_faces_preserve_rules_on_base_update
BEFORE UPDATE OF base_rules_text ON cards
WHEN OLD.base_rules_text IS NOT NEW.base_rules_text
BEGIN
    UPDATE printing_faces
    SET printed_rules_text = OLD.base_rules_text, inherits_logical_rules = 0
    WHERE card_key = OLD.card_key AND inherits_logical_rules = 1
      AND logical_face_index IN (
          SELECT face_index FROM card_faces WHERE card_key = OLD.card_key AND inherits_base_rules = 1
      );
END;

CREATE TABLE printing_images (
    image_id INTEGER PRIMARY KEY,
    printing_face_key INTEGER NOT NULL REFERENCES printing_faces(printing_face_key),
    kind TEXT NOT NULL CHECK (kind IN ('remote', 'fallback', 'local')),
    position INTEGER NOT NULL CHECK (position >= 0),
    source_image_id TEXT,
    provider TEXT,
    url TEXT,
    relative_path TEXT,
    sha256 TEXT,
    thumbnail_url_raw TEXT,
    extension_json_raw TEXT,
    derive_sizes INTEGER NOT NULL DEFAULT 0 CHECK (derive_sizes IN (0, 1)),
    thumbnail_url TEXT GENERATED ALWAYS AS (
        CASE WHEN derive_sizes = 1 THEN replace(url, '/large/', '/small/') ELSE thumbnail_url_raw END
    ) VIRTUAL,
    extension_json TEXT GENERATED ALWAYS AS (
        CASE WHEN derive_sizes = 1 THEN json_object('sizes', json_object(
            'small', replace(url, '/large/', '/small/'),
            'normal', replace(url, '/large/', '/normal/'),
            'large', url
        )) ELSE extension_json_raw END
    ) VIRTUAL NOT NULL CHECK (json_valid(extension_json)),
    UNIQUE (printing_face_key, kind, position),
    CHECK (
        derive_sizes = 0 OR (url IS NOT NULL AND instr(url, '/large/') > 0 AND
            thumbnail_url_raw IS NULL AND extension_json_raw IS NULL)
    ),
    CHECK (
        (kind = 'local' AND relative_path IS NOT NULL AND sha256 IS NOT NULL AND url IS NULL) OR
        (kind IN ('remote', 'fallback') AND url IS NOT NULL AND relative_path IS NULL)
    )
) STRICT;

CREATE VIEW v_printing_images AS
SELECT i.image_id, f.printing_id, f.face, i.kind, i.position, i.source_image_id, i.provider,
       i.url, i.thumbnail_url, i.relative_path, i.sha256, i.extension_json
FROM printing_images AS i
JOIN printing_faces AS f USING (printing_face_key);

CREATE TABLE rule_sources (
    source_id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    source_key TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    UNIQUE (game_id, source_key),
    UNIQUE (source_id, game_id)
) STRICT;

CREATE TABLE rule_source_editions (
    edition_id INTEGER PRIMARY KEY,
    source_id INTEGER NOT NULL,
    revision_sha256 TEXT NOT NULL CHECK (length(revision_sha256) = 64),
    title TEXT,
    url TEXT,
    locale TEXT,
    authority TEXT,
    version TEXT,
    published_on TEXT,
    effective_on TEXT,
    updated_on TEXT,
    archive_status TEXT,
    document_sha256 TEXT CHECK (
        document_sha256 IS NULL OR
        (length(document_sha256) = 64 AND document_sha256 NOT GLOB '*[^0-9a-f]*')
    ),
    file_path TEXT,
    scope_json TEXT CHECK (scope_json IS NULL OR json_valid(scope_json)),
    extensions_json TEXT NOT NULL CHECK (json_valid(extensions_json)),
    is_registry INTEGER NOT NULL CHECK (is_registry IN (0, 1)),
    media_type TEXT,
    byte_count INTEGER,
    game_id TEXT NOT NULL,
    UNIQUE (source_id, revision_sha256),
    UNIQUE (edition_id, game_id),
    FOREIGN KEY (source_id, game_id) REFERENCES rule_sources(source_id, game_id),
    CHECK (
        (document_sha256 IS NULL AND media_type IS NULL AND byte_count IS NULL) OR
        (document_sha256 IS NOT NULL AND
         media_type IS NOT NULL AND length(media_type) > 0 AND
         byte_count IS NOT NULL AND byte_count >= 0)
    )
) STRICT;

CREATE UNIQUE INDEX rule_source_registry_current ON rule_source_editions(source_id) WHERE is_registry = 1;

CREATE TABLE rule_entries (
    rule_revision_id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    entry_type TEXT NOT NULL CHECK (entry_type IN ('clauses', 'rulings', 'errata', 'formats')),
    rule_id TEXT NOT NULL,
    revision_sha256 TEXT NOT NULL CHECK (length(revision_sha256) = 64),
    source_id INTEGER REFERENCES rule_sources(source_id),
    source_url TEXT,
    published_on TEXT,
    effective_on TEXT,
    effective_through TEXT,
    applicable_from TEXT,
    summary TEXT,
    authority TEXT,
    verification TEXT NOT NULL CHECK (
        verification IN ('reviewed', 'publisher_ruling', 'extracted_text', 'provider_report')
    ),
    format_id TEXT,
    format_status TEXT,
    facts_json TEXT CHECK (facts_json IS NULL OR json_valid(facts_json)),
    scenario_json TEXT CHECK (scenario_json IS NULL OR json_valid(scenario_json)),
    expected_json TEXT CHECK (expected_json IS NULL OR json_valid(expected_json)),
    changes_json TEXT CHECK (changes_json IS NULL OR json_valid(changes_json)),
    card_patch_json TEXT CHECK (card_patch_json IS NULL OR json_valid(card_patch_json)),
    extensions_json TEXT NOT NULL CHECK (json_valid(extensions_json)),
    is_registry INTEGER NOT NULL CHECK (is_registry IN (0, 1)),
    registry_order INTEGER,
    UNIQUE (game_id, entry_type, rule_id, revision_sha256),
    UNIQUE (rule_revision_id, game_id)
) STRICT;

CREATE UNIQUE INDEX rule_entry_registry_current ON rule_entries(game_id, entry_type, rule_id) WHERE is_registry = 1;

CREATE INDEX rule_entry_schedule ON rule_entries(game_id, entry_type, effective_on, format_id);

CREATE TABLE rule_entry_cards (
    rule_revision_id INTEGER NOT NULL REFERENCES rule_entries(rule_revision_id) ON DELETE CASCADE,
    card_key INTEGER REFERENCES cards(card_key),
    unresolved_source_card_key TEXT,
    link_kind TEXT NOT NULL CHECK (link_kind IN ('applies_to', 'mentioned')),
    position INTEGER NOT NULL CHECK (position >= 0),
    CHECK ((card_key IS NULL) <> (unresolved_source_card_key IS NULL))
) STRICT;

CREATE UNIQUE INDEX rule_entry_cards_linked_key ON rule_entry_cards(rule_revision_id, link_kind, card_key)
    WHERE card_key IS NOT NULL;
CREATE UNIQUE INDEX rule_entry_cards_unresolved_key
    ON rule_entry_cards(rule_revision_id, link_kind, unresolved_source_card_key)
    WHERE unresolved_source_card_key IS NOT NULL;
CREATE INDEX rule_entry_cards_by_card ON rule_entry_cards(card_key, rule_revision_id)
    WHERE card_key IS NOT NULL;

CREATE VIEW v_rule_entry_cards AS
SELECT r.rule_revision_id, coalesce(c.card_id, r.unresolved_source_card_key) AS source_card_key,
       c.card_id, r.link_kind, r.position
FROM rule_entry_cards r LEFT JOIN cards c USING (card_key);

-- The two physical key forms still share one source identity per rule and link kind.
CREATE TRIGGER rule_entry_cards_check_source_key_on_insert
BEFORE INSERT ON rule_entry_cards
WHEN EXISTS (
    SELECT 1 FROM rule_entry_cards r
    WHERE r.rule_revision_id = NEW.rule_revision_id AND r.link_kind = NEW.link_kind
      AND r.unresolved_source_card_key = (SELECT card_id FROM cards WHERE card_key = NEW.card_key)
) OR EXISTS (
    SELECT 1 FROM rule_entry_cards r
    WHERE r.rule_revision_id = NEW.rule_revision_id AND r.link_kind = NEW.link_kind
      AND r.card_key = (SELECT card_key FROM cards WHERE card_id = NEW.unresolved_source_card_key)
)
BEGIN
    SELECT raise(ABORT, 'linked and unresolved rule cards share a source key');
END;

CREATE TRIGGER rule_entry_cards_check_source_key_on_update
BEFORE UPDATE OF rule_revision_id, link_kind, card_key, unresolved_source_card_key ON rule_entry_cards
WHEN EXISTS (
    SELECT 1 FROM rule_entry_cards r
    WHERE r.rule_revision_id = NEW.rule_revision_id AND r.link_kind = NEW.link_kind AND r.rowid <> OLD.rowid
      AND r.unresolved_source_card_key = (SELECT card_id FROM cards WHERE card_key = NEW.card_key)
) OR EXISTS (
    SELECT 1 FROM rule_entry_cards r
    WHERE r.rule_revision_id = NEW.rule_revision_id AND r.link_kind = NEW.link_kind AND r.rowid <> OLD.rowid
      AND r.card_key = (SELECT card_key FROM cards WHERE card_id = NEW.unresolved_source_card_key)
)
BEGIN
    SELECT raise(ABORT, 'linked and unresolved rule cards share a source key');
END;

CREATE TRIGGER rule_entry_cards_check_source_key_on_card_rename
BEFORE UPDATE OF card_id ON cards
WHEN OLD.card_id IS NOT NEW.card_id AND EXISTS (
    SELECT 1 FROM rule_entry_cards linked
    JOIN rule_entry_cards unresolved
      ON unresolved.rule_revision_id = linked.rule_revision_id AND unresolved.link_kind = linked.link_kind
    WHERE linked.card_key = OLD.card_key AND unresolved.unresolved_source_card_key = NEW.card_id
)
BEGIN
    SELECT raise(ABORT, 'card rename would duplicate a rule card source key');
END;

CREATE TABLE rule_clause_refs (
    rule_revision_id INTEGER NOT NULL REFERENCES rule_entries(rule_revision_id) ON DELETE CASCADE,
    reference_kind TEXT NOT NULL CHECK (reference_kind IN ('clause_refs', 'related_sources', 'evidence_sources')),
    position INTEGER NOT NULL CHECK (position >= 0),
    target_source_key TEXT NOT NULL,
    target_source_id INTEGER REFERENCES rule_sources(source_id),
    section_number TEXT,
    PRIMARY KEY (rule_revision_id, reference_kind, position)
) STRICT, WITHOUT ROWID;

CREATE INDEX rule_clause_refs_by_section ON rule_clause_refs(target_source_id, section_number);

CREATE TABLE rule_scopes (
    rule_revision_id INTEGER NOT NULL REFERENCES rule_entries(rule_revision_id) ON DELETE CASCADE,
    dimension TEXT NOT NULL CHECK (dimension IN ('regions', 'formats', 'events')),
    scope_value TEXT NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (rule_revision_id, dimension, scope_value)
) STRICT, WITHOUT ROWID;

CREATE INDEX rule_scopes_by_value ON rule_scopes(dimension, scope_value, rule_revision_id);

CREATE TABLE rule_format_card_statuses (
    rule_revision_id INTEGER NOT NULL REFERENCES rule_entries(rule_revision_id) ON DELETE CASCADE,
    status TEXT NOT NULL CHECK (
        status IN ('legal', 'limited_1', 'limited_2', 'banned', 'unreleased', 'uncertain')
    ),
    card_group TEXT NOT NULL CHECK (length(card_group) > 0),
    source_card_key TEXT NOT NULL,
    card_id TEXT REFERENCES cards(card_id),
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (rule_revision_id, status, card_group, source_card_key),
    CHECK (card_id IS NULL OR card_id = source_card_key)
) STRICT, WITHOUT ROWID;

CREATE INDEX rule_format_statuses_by_card ON rule_format_card_statuses(card_id, status, rule_revision_id);

CREATE TABLE rule_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    game_id TEXT NOT NULL REFERENCES games(game_id),
    as_of TEXT NOT NULL,
    region TEXT,
    format_id TEXT,
    event TEXT,
    is_current INTEGER NOT NULL CHECK (is_current IN (0, 1)),
    manifest_json TEXT NOT NULL CHECK (json_valid(manifest_json)),
    format_selection_json TEXT NOT NULL CHECK (json_valid(format_selection_json)),
    source_manifest_json TEXT NOT NULL CHECK (json_valid(source_manifest_json)),
    UNIQUE (snapshot_id, game_id)
) STRICT;

CREATE UNIQUE INDEX rule_snapshot_current
    ON rule_snapshots(game_id, coalesce(region, ''), coalesce(format_id, ''), coalesce(event, ''))
    WHERE is_current = 1;

CREATE INDEX rule_snapshots_by_scope ON rule_snapshots(game_id, region, format_id, as_of);

CREATE TABLE rule_snapshot_entries (
    snapshot_id TEXT NOT NULL,
    rule_revision_id INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    game_id TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, rule_revision_id),
    FOREIGN KEY (snapshot_id, game_id) REFERENCES rule_snapshots(snapshot_id, game_id) ON DELETE CASCADE,
    FOREIGN KEY (rule_revision_id, game_id) REFERENCES rule_entries(rule_revision_id, game_id)
) STRICT, WITHOUT ROWID;

CREATE TABLE rule_snapshot_sources (
    snapshot_id TEXT NOT NULL,
    edition_id INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (position >= 0),
    game_id TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, edition_id),
    FOREIGN KEY (snapshot_id, game_id) REFERENCES rule_snapshots(snapshot_id, game_id) ON DELETE CASCADE,
    FOREIGN KEY (edition_id, game_id) REFERENCES rule_source_editions(edition_id, game_id)
) STRICT, WITHOUT ROWID;

CREATE TABLE rule_keyword_references (
    edition_id INTEGER NOT NULL REFERENCES rule_source_editions(edition_id) ON DELETE CASCADE,
    keyword_id INTEGER NOT NULL REFERENCES keywords(keyword_id),
    display_label TEXT NOT NULL,
    section_number TEXT NOT NULL,
    page INTEGER NOT NULL CHECK (page > 0),
    summary TEXT NOT NULL,
    PRIMARY KEY (edition_id, keyword_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX rule_keyword_references_by_keyword ON rule_keyword_references(keyword_id, edition_id);

-- Separate the content that affects play from the editorial and embedding inputs.
CREATE TABLE card_gameplay_revisions (
    gameplay_sha256 TEXT NOT NULL CHECK (
        length(gameplay_sha256) = 64 AND gameplay_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    card_id TEXT NOT NULL REFERENCES cards(card_id),
    name TEXT NOT NULL,
    name_key TEXT NOT NULL,
    layout TEXT NOT NULL CHECK (length(layout) > 0),
    rules_language TEXT,
    rules_text TEXT NOT NULL,
    effect_text TEXT NOT NULL,
    gameplay_schema_ver TEXT NOT NULL CHECK (length(gameplay_schema_ver) > 0),
    gameplay_payload_json TEXT NOT NULL CHECK (
        json_valid(gameplay_payload_json) AND json_type(gameplay_payload_json) = 'object'
    ),
    applied_errata_json TEXT NOT NULL CHECK (json_valid(applied_errata_json)),
    PRIMARY KEY (gameplay_sha256, card_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX card_gameplay_revisions_by_card ON card_gameplay_revisions(card_id);

CREATE TABLE card_editorial_revisions (
    editorial_sha256 TEXT NOT NULL CHECK (
        length(editorial_sha256) = 64 AND editorial_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    card_id TEXT NOT NULL REFERENCES cards(card_id),
    rulings_json TEXT NOT NULL CHECK (json_valid(rulings_json)),
    pending_errata_json TEXT NOT NULL CHECK (json_valid(pending_errata_json)),
    effect_analysis_json TEXT NOT NULL CHECK (json_valid(effect_analysis_json)),
    embedding_text TEXT NOT NULL,
    PRIMARY KEY (editorial_sha256, card_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX card_editorial_revisions_by_card ON card_editorial_revisions(card_id);

-- Keep the original revision identity and source context for migration audits.
CREATE TABLE legacy_card_revision_map (
    legacy_revision_id TEXT PRIMARY KEY CHECK (
        length(legacy_revision_id) = 64 AND legacy_revision_id NOT GLOB '*[^0-9a-f]*'
    ),
    card_id TEXT NOT NULL,
    legacy_gameplay_sha256 TEXT NOT NULL CHECK (
        length(legacy_gameplay_sha256) = 64 AND legacy_gameplay_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    gameplay_sha256 TEXT NOT NULL,
    editorial_sha256 TEXT NOT NULL,
    numbered_sets_json TEXT NOT NULL CHECK (json_valid(numbered_sets_json)),
    source_fields_zlib BLOB NOT NULL,
    source_applied_errata_json TEXT NOT NULL CHECK (json_valid(source_applied_errata_json)),
    FOREIGN KEY (gameplay_sha256, card_id)
        REFERENCES card_gameplay_revisions(gameplay_sha256, card_id),
    FOREIGN KEY (editorial_sha256, card_id)
        REFERENCES card_editorial_revisions(editorial_sha256, card_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX legacy_card_revisions_by_card ON legacy_card_revision_map(card_id);

CREATE TABLE snapshot_cards (
    snapshot_id TEXT NOT NULL,
    card_id TEXT NOT NULL,
    game_id TEXT NOT NULL,
    gameplay_sha256 TEXT NOT NULL,
    editorial_sha256 TEXT NOT NULL,
    legality_status TEXT NOT NULL CHECK (
        legality_status IN ('legal', 'limited_1', 'limited_2', 'banned', 'unreleased', 'not_legal', 'unknown')
    ),
    copy_limit INTEGER CHECK (copy_limit >= 0),
    legacy_ban_status TEXT CHECK (legacy_ban_status IN ('banned', 'not_listed', 'unknown')),
    legacy_release_status TEXT CHECK (
        legacy_release_status IN ('numbered_set_released', 'numbered_set_upcoming', 'unconfirmed')
    ),
    PRIMARY KEY (snapshot_id, card_id),
    FOREIGN KEY (snapshot_id, game_id) REFERENCES rule_snapshots(snapshot_id, game_id) ON DELETE CASCADE,
    FOREIGN KEY (card_id, game_id) REFERENCES cards(card_id, game_id),
    FOREIGN KEY (gameplay_sha256, card_id)
        REFERENCES card_gameplay_revisions(gameplay_sha256, card_id),
    FOREIGN KEY (editorial_sha256, card_id)
        REFERENCES card_editorial_revisions(editorial_sha256, card_id),
    CHECK (
        (legality_status IN ('banned', 'unreleased', 'not_legal') AND copy_limit IS 0) OR
        (legality_status = 'limited_1' AND copy_limit IS 1) OR
        (legality_status = 'limited_2' AND copy_limit IS 2) OR
        (legality_status IN ('legal', 'unknown') AND (copy_limit IS NULL OR copy_limit > 0))
    ),
    CHECK ((legacy_ban_status IS NULL) = (legacy_release_status IS NULL))
) STRICT, WITHOUT ROWID;

CREATE INDEX snapshot_cards_by_card ON snapshot_cards(card_id, snapshot_id);

CREATE VIEW v_snapshot_card_context AS
SELECT s.snapshot_id, s.game_id, s.as_of, s.region, s.format_id, s.event, s.is_current,
       a.card_id, r.name, r.layout, r.rules_language, r.rules_text, r.effect_text,
       r.gameplay_schema_ver, r.gameplay_payload_json, a.gameplay_sha256, a.editorial_sha256,
       a.legality_status, a.copy_limit, a.legacy_ban_status, a.legacy_release_status
FROM snapshot_cards a
JOIN rule_snapshots s USING (snapshot_id, game_id)
JOIN card_gameplay_revisions r USING (gameplay_sha256, card_id);

CREATE TABLE effect_blobs (
    blob_sha256 TEXT PRIMARY KEY CHECK (
        length(blob_sha256) = 64 AND blob_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    ir_abi_version INTEGER NOT NULL CHECK (ir_abi_version > 0),
    dialect_abi_version INTEGER NOT NULL CHECK (dialect_abi_version > 0),
    status TEXT NOT NULL CHECK (status IN ('base_rules', 'executable', 'unimplemented')),
    source_yaml_sha256 TEXT NOT NULL CHECK (
        length(source_yaml_sha256) = 64 AND source_yaml_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    ast_json TEXT NOT NULL CHECK (json_valid(ast_json)),
    bytecode_blob BLOB NOT NULL
) STRICT;

CREATE TABLE effect_releases (
    release_id TEXT PRIMARY KEY CHECK (
        length(release_id) = 64 AND release_id NOT GLOB '*[^0-9a-f]*'
    ),
    game_id TEXT NOT NULL REFERENCES games(game_id),
    snapshot_id TEXT NOT NULL,
    ir_abi_version INTEGER NOT NULL CHECK (ir_abi_version > 0),
    dialect_abi_version INTEGER NOT NULL CHECK (dialect_abi_version > 0),
    compiler_git_commit TEXT NOT NULL,
    ruleset_git_commit TEXT NOT NULL,
    created_at TEXT NOT NULL,
    pack_sha256 TEXT CHECK (
        pack_sha256 IS NULL OR (length(pack_sha256) = 64 AND pack_sha256 NOT GLOB '*[^0-9a-f]*')
    ),
    manifest_json TEXT NOT NULL CHECK (json_valid(manifest_json) AND json_type(manifest_json) = 'object'),
    FOREIGN KEY (snapshot_id, game_id) REFERENCES rule_snapshots(snapshot_id, game_id)
) STRICT;

CREATE INDEX effect_releases_by_snapshot ON effect_releases(snapshot_id);

CREATE TABLE effect_release_slots (
    release_id TEXT NOT NULL REFERENCES effect_releases(release_id) ON DELETE CASCADE,
    card_id TEXT NOT NULL,
    gameplay_sha256 TEXT NOT NULL,
    slot TEXT NOT NULL CHECK (length(slot) > 0),
    blob_sha256 TEXT NOT NULL REFERENCES effect_blobs(blob_sha256),
    PRIMARY KEY (release_id, card_id, slot),
    FOREIGN KEY (gameplay_sha256, card_id)
        REFERENCES card_gameplay_revisions(gameplay_sha256, card_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX effect_release_slots_by_blob ON effect_release_slots(blob_sha256);

-- The view lets both write triggers use the same snapshot and ABI check.
CREATE VIEW v_effect_release_slot_context AS
SELECT r.release_id, s.card_id, s.gameplay_sha256, r.ir_abi_version, r.dialect_abi_version
FROM effect_releases r
JOIN snapshot_cards s USING (snapshot_id, game_id);

CREATE TRIGGER effect_release_slots_validate_insert
BEFORE INSERT ON effect_release_slots
WHEN NOT EXISTS (
    SELECT 1
    FROM v_effect_release_slot_context s
    JOIN effect_blobs b USING (ir_abi_version, dialect_abi_version)
    WHERE s.release_id = NEW.release_id AND s.card_id = NEW.card_id
      AND s.gameplay_sha256 = NEW.gameplay_sha256 AND b.blob_sha256 = NEW.blob_sha256
)
BEGIN
    SELECT raise(ABORT, 'effect slot disagrees with release snapshot or ABI');
END;

CREATE TRIGGER effect_release_slots_validate_update
BEFORE UPDATE OF release_id, card_id, gameplay_sha256, blob_sha256 ON effect_release_slots
WHEN NOT EXISTS (
    SELECT 1
    FROM v_effect_release_slot_context s
    JOIN effect_blobs b USING (ir_abi_version, dialect_abi_version)
    WHERE s.release_id = NEW.release_id AND s.card_id = NEW.card_id
      AND s.gameplay_sha256 = NEW.gameplay_sha256 AND b.blob_sha256 = NEW.blob_sha256
)
BEGIN
    SELECT raise(ABORT, 'effect slot disagrees with release snapshot or ABI');
END;

CREATE TRIGGER effect_release_preserve_slot_context
BEFORE UPDATE OF snapshot_id, game_id, ir_abi_version, dialect_abi_version ON effect_releases
WHEN (OLD.snapshot_id <> NEW.snapshot_id OR OLD.game_id <> NEW.game_id OR
      OLD.ir_abi_version <> NEW.ir_abi_version OR OLD.dialect_abi_version <> NEW.dialect_abi_version)
  AND EXISTS (SELECT 1 FROM effect_release_slots WHERE release_id = OLD.release_id)
BEGIN
    SELECT raise(ABORT, 'effect release has published slots');
END;

CREATE TRIGGER effect_blob_preserve_slot_context
BEFORE UPDATE OF ir_abi_version, dialect_abi_version ON effect_blobs
WHEN (OLD.ir_abi_version <> NEW.ir_abi_version OR OLD.dialect_abi_version <> NEW.dialect_abi_version)
  AND EXISTS (SELECT 1 FROM effect_release_slots WHERE blob_sha256 = OLD.blob_sha256)
BEGIN
    SELECT raise(ABORT, 'effect blob has published slots');
END;

CREATE TRIGGER snapshot_card_preserve_published_gameplay
BEFORE UPDATE OF snapshot_id, card_id, gameplay_sha256 ON snapshot_cards
WHEN (OLD.snapshot_id <> NEW.snapshot_id OR OLD.card_id <> NEW.card_id OR
      OLD.gameplay_sha256 <> NEW.gameplay_sha256)
  AND EXISTS (
    SELECT 1 FROM effect_releases r JOIN effect_release_slots s USING (release_id)
    WHERE r.snapshot_id = OLD.snapshot_id AND s.card_id = OLD.card_id
  )
BEGIN
    SELECT raise(ABORT, 'snapshot card has published effect slots');
END;

CREATE TRIGGER snapshot_card_preserve_published_gameplay_on_delete
BEFORE DELETE ON snapshot_cards
WHEN EXISTS (
    SELECT 1 FROM effect_releases r JOIN effect_release_slots s USING (release_id)
    WHERE r.snapshot_id = OLD.snapshot_id AND s.card_id = OLD.card_id
)
BEGIN
    SELECT raise(ABORT, 'snapshot card has published effect slots');
END;

CREATE TABLE reference_decks (
    deck_id TEXT PRIMARY KEY CHECK (length(deck_id) > 0),
    game_id TEXT NOT NULL REFERENCES games(game_id),
    name TEXT NOT NULL,
    target_format TEXT,
    deck_sha256 TEXT NOT NULL CHECK (
        length(deck_sha256) = 64 AND deck_sha256 NOT GLOB '*[^0-9a-f]*'
    ),
    metadata_json TEXT NOT NULL CHECK (json_valid(metadata_json) AND json_type(metadata_json) = 'object'),
    UNIQUE (deck_id, game_id)
) STRICT;

CREATE INDEX reference_decks_by_hash ON reference_decks(deck_sha256);
CREATE INDEX reference_decks_by_game ON reference_decks(game_id, target_format);

CREATE TABLE reference_deck_entries (
    deck_id TEXT NOT NULL,
    section TEXT NOT NULL CHECK (length(section) > 0),
    card_id TEXT NOT NULL,
    game_id TEXT NOT NULL,
    count INTEGER NOT NULL CHECK (count BETWEEN 1 AND 255),
    preferred_printing_id TEXT,
    position INTEGER NOT NULL CHECK (position >= 0),
    PRIMARY KEY (deck_id, section, card_id),
    UNIQUE (deck_id, section, position),
    FOREIGN KEY (deck_id, game_id) REFERENCES reference_decks(deck_id, game_id) ON DELETE CASCADE,
    FOREIGN KEY (card_id, game_id) REFERENCES cards(card_id, game_id),
    FOREIGN KEY (preferred_printing_id, game_id) REFERENCES printings(printing_id, game_id)
) STRICT, WITHOUT ROWID;

CREATE INDEX reference_deck_entries_by_printing ON reference_deck_entries(preferred_printing_id)
    WHERE preferred_printing_id IS NOT NULL;

CREATE TRIGGER reference_deck_entry_validate_printing
BEFORE INSERT ON reference_deck_entries
WHEN NEW.preferred_printing_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM printing_faces
    WHERE printing_id = NEW.preferred_printing_id
      AND card_key = (SELECT card_key FROM cards WHERE card_id = NEW.card_id)
)
BEGIN
    SELECT raise(ABORT, 'preferred printing does not contain the deck card');
END;

CREATE TRIGGER reference_deck_entry_validate_printing_on_update
BEFORE UPDATE OF card_id, preferred_printing_id ON reference_deck_entries
WHEN NEW.preferred_printing_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM printing_faces
    WHERE printing_id = NEW.preferred_printing_id
      AND card_key = (SELECT card_key FROM cards WHERE card_id = NEW.card_id)
)
BEGIN
    SELECT raise(ABORT, 'preferred printing does not contain the deck card');
END;

CREATE TRIGGER printing_face_preserve_preferred_printing
BEFORE DELETE ON printing_faces
WHEN EXISTS (
    SELECT 1 FROM reference_deck_entries
    WHERE preferred_printing_id = OLD.printing_id
      AND card_id = (SELECT card_id FROM cards WHERE card_key = OLD.card_key)
) AND NOT EXISTS (
    SELECT 1 FROM printing_faces
    WHERE printing_id = OLD.printing_id AND card_key = OLD.card_key
      AND printing_face_key <> OLD.printing_face_key
)
BEGIN
    SELECT raise(ABORT, 'printing face is used by a reference deck');
END;

CREATE TRIGGER printing_face_preserve_preferred_printing_on_update
BEFORE UPDATE OF printing_id, card_key ON printing_faces
WHEN (OLD.printing_id <> NEW.printing_id OR OLD.card_key <> NEW.card_key) AND EXISTS (
    SELECT 1 FROM reference_deck_entries
    WHERE preferred_printing_id = OLD.printing_id
      AND card_id = (SELECT card_id FROM cards WHERE card_key = OLD.card_key)
) AND NOT EXISTS (
    SELECT 1 FROM printing_faces
    WHERE printing_id = OLD.printing_id AND card_key = OLD.card_key
      AND printing_face_key <> OLD.printing_face_key
)
BEGIN
    SELECT raise(ABORT, 'printing face is used by a reference deck');
END;

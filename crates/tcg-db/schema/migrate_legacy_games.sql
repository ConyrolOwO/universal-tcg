-- The caller has attached the V1 catalog read-only as legacy.
INSERT INTO main.games (game_id, label, source_json)
SELECT game_id, label, source_json
FROM legacy.games
ORDER BY game_id;

use std::{collections::BTreeMap, num::NonZeroU32};

use tcg_core::{SeatId, SnapshotIdentity};
use tcg_pack::{DeckEntry, DeckMeta, DeckSpec};

use super::{CheckpointError, CheckpointRandom, JournalChoice, MatchOrigin, Result, Selection};

#[derive(Default)]
pub(super) struct Writer(Vec<u8>);

impl Writer {
    pub(super) fn finish(self) -> Vec<u8> {
        self.0
    }

    pub(super) fn raw(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    pub(super) fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(super) fn u16(&mut self, value: u16) {
        self.raw(&value.to_le_bytes());
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.raw(&value.to_le_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.raw(&value.to_le_bytes());
    }

    pub(super) fn i32(&mut self, value: i32) {
        self.raw(&value.to_le_bytes());
    }

    pub(super) fn count(&mut self, size: usize) -> Result<()> {
        self.u32(u32::try_from(size).map_err(|_| CheckpointError::Format("item count"))?);
        Ok(())
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) -> Result<()> {
        self.count(bytes.len())?;
        self.raw(bytes);
        Ok(())
    }

    pub(super) fn list<T>(
        &mut self,
        values: &[T],
        mut encode: impl FnMut(&mut Self, &T) -> Result<()>,
    ) -> Result<()> {
        self.count(values.len())?;
        for value in values {
            encode(self, value)?;
        }
        Ok(())
    }

    pub(super) fn seat(&mut self, seat: Option<SeatId>) {
        self.u8(seat.map_or(u8::MAX, SeatId::index));
    }

    pub(super) fn identity(&mut self, identity: SnapshotIdentity) {
        self.raw(&identity.pack_sha256);
        self.u16(identity.ir_abi_version);
        self.u16(identity.dialect_abi_version);
    }

    fn string(&mut self, text: &str) -> Result<()> {
        self.bytes(text.as_bytes())
    }

    fn optional_string(&mut self, value: Option<&str>) -> Result<()> {
        self.u8(u8::from(value.is_some()));
        if let Some(text) = value {
            self.string(text)?;
        }
        Ok(())
    }

    fn indices(&mut self, values: &[u16]) -> Result<()> {
        self.list(values, |writer, &value| {
            writer.u16(value);
            Ok(())
        })
    }

    fn section_entry(&mut self, entry: &DeckEntry) -> Result<()> {
        self.string(&entry.card_id)?;
        self.u8(entry.count);
        self.optional_string(entry.preferred_printing_id.as_deref())
    }

    fn deck(&mut self, deck: &DeckSpec) -> Result<()> {
        self.string(&deck.game_id)?;
        self.string(&deck.name)?;
        self.optional_string(deck.target_format.as_deref())?;
        self.count(deck.sections.len())?;
        for (section, entries) in &deck.sections {
            self.string(section)?;
            self.list(entries, Self::section_entry)?;
        }
        let metadata = &deck.metadata;
        self.string(&metadata.origin_kind)?;
        for text in [
            &metadata.source_ref,
            &metadata.source_url,
            &metadata.event,
            &metadata.event_date,
            &metadata.parent_deck_sha256,
        ] {
            self.optional_string(text.as_deref())?;
        }
        self.list(&metadata.tags, |writer, tag| writer.string(tag))?;
        self.count(metadata.attributes.len())?;
        for (key, value) in &metadata.attributes {
            self.string(key)?;
            self.string(value)?;
        }
        Ok(())
    }

    pub(super) fn origin(&mut self, origin: &MatchOrigin) -> Result<()> {
        for deck in &origin.decks {
            self.deck(deck)?;
        }
        self.seat(origin.first);
        match &origin.random {
            CheckpointRandom::Seed(seed) => {
                self.u8(0);
                self.u64(*seed);
            }
            CheckpointRandom::Scripted(words) => {
                self.u8(1);
                self.list(words, |writer, &word| {
                    writer.u64(word);
                    Ok(())
                })?;
            }
        }
        for indices in &origin.mulligans {
            self.indices(indices)?;
        }
        Ok(())
    }

    pub(super) fn journal_choice(&mut self, choice: &JournalChoice) -> Result<()> {
        self.seat(Some(choice.actor));
        self.u32(choice.request.get());
        self.raw(&choice.offer_sha256);
        match &choice.selection {
            Selection::Option(index) => {
                self.u8(0);
                self.u16(*index);
            }
            Selection::Set(indices) => {
                self.u8(1);
                self.indices(indices)?;
            }
            Selection::Allocate(indices) => {
                self.u8(2);
                self.list(indices, |writer, &(index, amount)| {
                    writer.u16(index);
                    writer.i32(amount);
                    Ok(())
                })?;
            }
        }
        Ok(())
    }
}

pub(super) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(super) fn new(bytes: &'a [u8]) -> Self {
        Self(bytes)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        let (segment, rest) = self
            .0
            .split_at_checked(count)
            .ok_or(CheckpointError::Format("truncated field"))?;
        self.0 = rest;
        Ok(segment)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().expect("exact field length"))
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.array::<1>()?[0])
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        self.array().map(u16::from_le_bytes)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn i32(&mut self) -> Result<i32> {
        self.array().map(i32::from_le_bytes)
    }

    fn count(&mut self, bytes_per_item: usize) -> Result<usize> {
        let count = self.u32()? as usize;
        if count > self.0.len() / bytes_per_item {
            return Err(CheckpointError::Format("truncated collection"));
        }
        Ok(count)
    }

    pub(super) fn bytes(&mut self) -> Result<&'a [u8]> {
        let count = self.count(1)?;
        self.take(count)
    }

    pub(super) fn list<T>(
        &mut self,
        bytes_per_item: usize,
        mut decode: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<Vec<T>> {
        let count = self.count(bytes_per_item)?;
        (0..count).map(|_| decode(self)).collect()
    }

    fn seat(&mut self) -> Result<Option<SeatId>> {
        match self.u8()? {
            index @ (0 | 1) => Ok(SeatId::new(index)),
            u8::MAX => Ok(None),
            _ => Err(CheckpointError::Format("seat")),
        }
    }

    pub(super) fn identity(&mut self) -> Result<SnapshotIdentity> {
        Ok(SnapshotIdentity {
            pack_sha256: self.array()?,
            ir_abi_version: self.u16()?,
            dialect_abi_version: self.u16()?,
        })
    }

    fn string(&mut self) -> Result<String> {
        String::from_utf8(self.bytes()?.to_vec()).map_err(|_| CheckpointError::Format("UTF-8"))
    }

    fn optional_string(&mut self) -> Result<Option<String>> {
        match self.u8()? {
            0 => Ok(None),
            1 => self.string().map(Some),
            _ => Err(CheckpointError::Format("optional string")),
        }
    }

    fn indices(&mut self) -> Result<Vec<u16>> {
        self.list(2, Self::u16)
    }

    fn section_entry(&mut self) -> Result<DeckEntry> {
        Ok(DeckEntry {
            card_id: self.string()?,
            count: self.u8()?,
            preferred_printing_id: self.optional_string()?,
        })
    }

    fn map<K: Ord, V>(
        &mut self,
        bytes_per_pair: usize,
        mut read_pair: impl FnMut(&mut Self) -> Result<(K, V)>,
    ) -> Result<BTreeMap<K, V>> {
        let count = self.count(bytes_per_pair)?;
        let mut map = BTreeMap::new();
        for _ in 0..count {
            let (key, value) = read_pair(self)?;
            if map.insert(key, value).is_some() {
                return Err(CheckpointError::Format("duplicate deck field"));
            }
        }
        Ok(map)
    }

    fn deck(&mut self) -> Result<DeckSpec> {
        Ok(DeckSpec {
            game_id: self.string()?,
            name: self.string()?,
            target_format: self.optional_string()?,
            sections: self.map(8, |reader| {
                Ok((reader.string()?, reader.list(6, Self::section_entry)?))
            })?,
            metadata: DeckMeta {
                origin_kind: self.string()?,
                source_ref: self.optional_string()?,
                source_url: self.optional_string()?,
                event: self.optional_string()?,
                event_date: self.optional_string()?,
                parent_deck_sha256: self.optional_string()?,
                tags: self.list(4, Self::string)?,
                attributes: self.map(8, |reader| Ok((reader.string()?, reader.string()?)))?,
            },
        })
    }

    pub(super) fn origin(&mut self) -> Result<MatchOrigin> {
        let decks = [self.deck()?, self.deck()?];
        let first = self.seat()?;
        let random = match self.u8()? {
            0 => CheckpointRandom::Seed(self.u64()?),
            1 => CheckpointRandom::Scripted(self.list(8, Self::u64)?),
            _ => return Err(CheckpointError::Format("random source")),
        };
        let mulligans = [self.indices()?, self.indices()?];
        Ok(MatchOrigin {
            decks,
            first,
            random,
            mulligans,
        })
    }

    pub(super) fn journal_choice(&mut self) -> Result<JournalChoice> {
        let actor = self
            .seat()?
            .ok_or(CheckpointError::Format("missing chooser"))?;
        let request =
            NonZeroU32::new(self.u32()?).ok_or(CheckpointError::Format("missing request"))?;
        let offer_sha256 = self.array()?;
        let selection = match self.u8()? {
            0 => Selection::Option(self.u16()?),
            1 => Selection::Set(self.indices()?),
            2 => Selection::Allocate(self.list(6, |reader| Ok((reader.u16()?, reader.i32()?)))?),
            _ => return Err(CheckpointError::Format("journal answer")),
        };
        Ok(JournalChoice {
            actor,
            request,
            offer_sha256,
            selection,
        })
    }
}

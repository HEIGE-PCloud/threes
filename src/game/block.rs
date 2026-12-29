#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy, Debug)]
pub enum Block {
    B1 = 0,
    B2 = 1,
    B3 = 2,
    B6 = 3,
    B12 = 4,
    B24 = 5,
    B48 = 6,
    B96 = 7,
    B192 = 8,
    B384 = 9,
    B768 = 10,
    B1536 = 11,
    B3072 = 12,
    B6144 = 13,
    B12288 = 14,
}

impl Block {
    /// Returns the next smaller block in rank order.
    pub const fn previous(self) -> Option<Self> {
        use Block::*;
        match self {
            B1 => None,
            B2 => Some(B1),
            B3 => Some(B2),
            B6 => Some(B3),
            B12 => Some(B6),
            B24 => Some(B12),
            B48 => Some(B24),
            B96 => Some(B48),
            B192 => Some(B96),
            B384 => Some(B192),
            B768 => Some(B384),
            B1536 => Some(B768),
            B3072 => Some(B1536),
            B6144 => Some(B3072),
            B12288 => Some(B6144),
        }
    }

    pub const fn merge(self: Block, other: Block) -> Option<Block> {
        use Block::*;
        match (self, other) {
            (B1, B2) | (B2, B1) => Some(B3),
            (B1, B1) | (B2, B2) => None,
            (B3, B3) => Some(B6),
            (B6, B6) => Some(B12),
            (B12, B12) => Some(B24),
            (B24, B24) => Some(B48),
            (B48, B48) => Some(B96),
            (B96, B96) => Some(B192),
            (B192, B192) => Some(B384),
            (B384, B384) => Some(B768),
            (B768, B768) => Some(B1536),
            (B1536, B1536) => Some(B3072),
            (B3072, B3072) => Some(B6144),
            (B6144, B6144) => Some(B12288),
            _ => None,
        }
    }

    /// B3 scores 3 points and each subsequent rank triples the score.
    pub const fn score(self) -> u32 {
        match self {
            Self::B1 | Self::B2 => 0,
            _ => 3_u32.pow(self as u32 - 1),
        }
    }

    pub fn value(self: Block) -> i32 {
        match self {
            Block::B1 => 1,
            Block::B2 => 2,
            Block::B3 => 3,
            Block::B6 => 6,
            Block::B12 => 12,
            Block::B24 => 24,
            Block::B48 => 48,
            Block::B96 => 96,
            Block::B192 => 192,
            Block::B384 => 384,
            Block::B768 => 768,
            Block::B1536 => 1536,
            Block::B3072 => 3072,
            Block::B6144 => 6144,
            Block::B12288 => 12288,
        }
    }
}

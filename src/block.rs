#[derive(PartialEq, PartialOrd, Clone, Copy, Debug)]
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
    pub fn merge(self: Block, other: Block) -> Option<Block> {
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
}

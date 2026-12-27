#[macro_export]
macro_rules! board {
    (@cell _) => { None };
    (@cell 1) => { Some($crate::Block::B1) };
    (@cell 2) => { Some($crate::Block::B2) };
    (@cell 3) => { Some($crate::Block::B3) };
    (@cell 6) => { Some($crate::Block::B6) };
    (@cell 12) => { Some($crate::Block::B12) };
    (@cell 24) => { Some($crate::Block::B24) };
    (@cell 48) => { Some($crate::Block::B48) };
    (@cell 96) => { Some($crate::Block::B96) };
    (@cell 192) => { Some($crate::Block::B192) };
    (@cell 384) => { Some($crate::Block::B384) };
    (@cell 768) => { Some($crate::Block::B768) };
    (@cell 1536) => { Some($crate::Block::B1536) };
    (@cell 3072) => { Some($crate::Block::B3072) };
    (@cell 6144) => { Some($crate::Block::B6144) };
    (@cell 12288) => { Some($crate::Block::B12288) };
    (@cell $invalid:tt) => {
      compile_error!(concat!(stringify!($invalid), " is not a valid block"))
    };

    ($($($x:tt),+);+ $(;)?) => {
        $crate::Board::from([$([$($crate::board!(@cell $x)),+]),+])
    };
}

#[cfg(test)]
mod tests {
    use crate::Block::*;
    use crate::Board;

    #[test]
    fn test_macro() {
        let board = board![
          1, 2, 3, 6;
          12, 24, 48, 96;
          192, 384, 768, 1536;
          3072, 6144, 12288, _;
        ];
        let expected = Board::from([
            [Some(B1), Some(B2), Some(B3), Some(B6)],
            [Some(B12), Some(B24), Some(B48), Some(B96)],
            [Some(B192), Some(B384), Some(B768), Some(B1536)],
            [Some(B3072), Some(B6144), Some(B12288), None]
        ]);
        assert_eq!(board, expected);
    }
}

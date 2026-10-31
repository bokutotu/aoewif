{-# LANGUAGE QuasiQuotes #-}

module Aoewif.Target.Cuda.Mbarrier (
    Mbarrier (..),
)
where

import                          Aoewif.Target.Cuda.AsmOperand (RegisterConstraint (..),
                                                               input, writeOnly)
import {-# SOURCE #-}           Aoewif.Target.Cuda.Expr       (Expr)
import                          Aoewif.Target.Cuda.Render     (Render (..))
import                          Aoewif.Target.Template        (template)

data Mbarrier
    = MbarrierInit
        { barrierAddress :: Expr
        , arrivalCount   :: Integer
        }
    | MbarrierArrive
        { stateOutput    :: Expr
        , barrierAddress :: Expr
        }
    | MbarrierTestWait
        { completeOutput :: Expr
        , barrierAddress :: Expr
        , stateInput     :: Expr
        }
    | MbarrierInval
        { barrierAddress :: Expr
        }
    deriving stock (Eq, Show)

instance Render Mbarrier where
    render (MbarrierInit address count) =
        [template|
        asm volatile(
            "mbarrier.init.shared.b64 [%0], ${countText};\n"
            :
            : ${addressText}
            : "memory"
        )
        |]
      where
        addressText = render (input RegU32 address)
        countText = show count
    render (MbarrierArrive state address) =
        [template|
        asm volatile(
            "mbarrier.arrive.shared.b64 %0, [%1];\n"
            : ${stateText}
            : ${addressText}
            : "memory"
        )
        |]
      where
        stateText = render (writeOnly RegU64 state)
        addressText = render (input RegU32 address)
    render (MbarrierTestWait complete address state) =
        [template|
        asm volatile(
            "{\n"
            "  .reg .pred ready;\n"
            "  mbarrier.test_wait.shared.b64 ready, [%1], %2;\n"
            "  selp.u32 %0, 1, 0, ready;\n"
            "}\n"
            : ${completeText}
            : ${addressText}, ${stateText}
            : "memory"
        )
        |]
      where
        completeText = render (writeOnly RegU32 complete)
        addressText = render (input RegU32 address)
        stateText = render (input RegU64 state)
    render (MbarrierInval address) =
        [template|
        asm volatile(
            "mbarrier.inval.shared.b64 [%0];\n"
            :
            : ${addressText}
            : "memory"
        )
        |]
      where
        addressText = render (input RegU32 address)

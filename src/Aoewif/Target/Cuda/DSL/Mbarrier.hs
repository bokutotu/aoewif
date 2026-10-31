module Aoewif.Target.Cuda.DSL.Mbarrier (
    mbarrierInit,
    mbarrierArrive,
    mbarrierTestWait,
    mbarrierInval,
)
where

import           Aoewif.Target.Cuda.DSL.Builder (Block, expr_)
import           Aoewif.Target.Cuda.Expr        (Expr (..))
import           Aoewif.Target.Cuda.Mbarrier    (Mbarrier (..))

mbarrierInit :: Expr -> Integer -> Block ()
mbarrierInit address count =
    expr_ (MbarrierExpr (MbarrierInit address count))

mbarrierArrive :: Expr -> Expr -> Block ()
mbarrierArrive state address =
    expr_ (MbarrierExpr (MbarrierArrive state address))

mbarrierTestWait :: Expr -> Expr -> Expr -> Block ()
mbarrierTestWait complete address state =
    expr_ (MbarrierExpr (MbarrierTestWait complete address state))

mbarrierInval :: Expr -> Block ()
mbarrierInval address =
    expr_ (MbarrierExpr (MbarrierInval address))

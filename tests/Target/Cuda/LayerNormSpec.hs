{-# LANGUAGE TemplateHaskell #-}

module Target.Cuda.LayerNormSpec (spec) where

import qualified Aoewif.Target.Cuda.Codegen  as Codegen
import           Aoewif.Target.Cuda.DSL      hiding (cuda, input)
import           Aoewif.Target.Cuda.Expr     (Expr (MbarrierExpr))
import           Aoewif.Target.Cuda.External (external)
import           Aoewif.Target.Cuda.Mbarrier (Mbarrier (MbarrierTestWait))
import           Aoewif.Target.Cuda.Stmt     (Stmt (ExprStmt, For))
import           Aoewif.Target.Cuda.TH       (cuda)
import           Prelude                     hiding (sum)
import           Test.Hspec                  (Spec, describe, it, shouldBe)

genericToShared :: Expr -> Expr
genericToShared = external "__cvta_generic_to_shared"

shuffleDown :: Expr -> Expr -> Expr -> Expr
shuffleDown = external "__shfl_down_sync"

reciprocalSqrt :: Expr -> Expr
reciprocalSqrt = external "rsqrtf"

spec :: Spec
spec = describe "reference kernels" $ do
    -- Launch with grid=(rows, 1, 1), block=(256, 1, 1) on sm_80 or newer.
    -- input/output: row-major [rows, features]; gamma/beta: [features].
    -- Requires features > 0, epsilon > 0, and output disjoint from the inputs.
    it "generates the LayerNorm reference kernel" $ do
        expected <- readFile "reference_kernel/layernorm.cu"
        let generated =
                Codegen.generate $
                    $( cuda
                        [|
                            kernel "layernorm" $ do
                                input <- parameter (Pointer (Const F32))
                                gamma <- parameter (Pointer (Const F32))
                                beta <- parameter (Pointer (Const F32))
                                output <- parameter (Pointer F32)
                                rows <- parameter U32
                                features <- parameter U32
                                epsilon <- parameter F32
                                body $ do
                                    row <- define (Const U32) blockIdxX
                                    -- The guard is uniform across the CTA, including all synchronization.
                                    if_ (row .< rows) $ do
                                        thread <- define (Const U32) threadIdxX
                                        lane <- define (Const U32) (thread .% int 32)
                                        warp <- define (Const U32) (thread ./ int 32)
                                        offset <- define (Const USize) (cast USize row .* features)
                                        barrier <- shared Align8 U64 (int 1)
                                        partialSums <- shared NaturalAlignment F32 (int 8)
                                        mean <- shared NaturalAlignment F32 (int 1)
                                        inverseStddev <- shared NaturalAlignment F32 (int 1)
                                        barrierAddress <- define (Const U32) (cast U32 (genericToShared barrier))
                                        -- One arrival per warp, not per thread.
                                        if_ (thread .== int 0) $
                                            mbarrierInit barrierAddress 8
                                        -- Publish initialization before any thread uses the barrier.
                                        syncThreads
                                        -- Compute the mean: sum(x) / features.
                                        sum <- define F32 (float 0)
                                        for_ USize thread (.+ int 256) (.< features) $ \column ->
                                            sum .= sum .+ input ! (offset .+ column)
                                        for_ U32 (int 16) (./ int 2) (./= int 0) $ \distance ->
                                            sum .= sum .+ shuffleDown (int 0xffffffff) sum distance
                                        if_ (lane .== int 0) $ do
                                            -- Each warp leader publishes its partial sum before arriving.
                                            partialSums ! warp .= sum
                                            state <- declare U64
                                            mbarrierArrive state barrierAddress
                                            if_ (thread .== int 0) $ do
                                                complete <- define U32 (int 0)
                                                emit $
                                                    For
                                                        Nothing
                                                        (complete .== int 0)
                                                        Nothing
                                                        [ExprStmt (MbarrierExpr (MbarrierTestWait complete barrierAddress state))]
                                                -- All eight warp leaders' partial sums are now visible.
                                                total <- define F32 (float 0)
                                                for_ U32 (int 0) (.+ int 1) (.< int 8) $ \sourceWarp ->
                                                    total .= total .+ partialSums ! sourceWarp
                                                mean ! int 0 .= total ./ cast F32 features
                                        -- Publish the mean and finish reading partialSums before reusing it.
                                        syncThreads
                                        -- Compute the variance: sum((x - mean)^2) / features.
                                        squaredDifferenceSum <- define F32 (float 0)
                                        for_ USize thread (.+ int 256) (.< features) $ \column -> do
                                            difference <- define (Const F32) (input ! (offset .+ column) .- mean ! int 0)
                                            squaredDifferenceSum .= squaredDifferenceSum .+ difference .* difference
                                        for_ U32 (int 16) (./ int 2) (./= int 0) $ \distance ->
                                            squaredDifferenceSum .= squaredDifferenceSum .+ shuffleDown (int 0xffffffff) squaredDifferenceSum distance
                                        if_ (lane .== int 0) $ do
                                            partialSums ! warp .= squaredDifferenceSum
                                            -- The barrier has advanced; obtain a token for the second phase.
                                            state <- declare U64
                                            mbarrierArrive state barrierAddress
                                            if_ (thread .== int 0) $ do
                                                complete <- define U32 (int 0)
                                                emit $
                                                    For
                                                        Nothing
                                                        (complete .== int 0)
                                                        Nothing
                                                        [ExprStmt (MbarrierExpr (MbarrierTestWait complete barrierAddress state))]
                                                totalSquaredDifference <- define F32 (float 0)
                                                for_ U32 (int 0) (.+ int 1) (.< int 8) $ \sourceWarp ->
                                                    totalSquaredDifference .= totalSquaredDifference .+ partialSums ! sourceWarp
                                                variance <- define (Const F32) (totalSquaredDifference ./ cast F32 features)
                                                inverseStddev ! int 0 .= reciprocalSqrt (variance .+ epsilon)
                                        -- Publish inverseStddev and finish barrier operations before invalidation.
                                        syncThreads
                                        if_ (thread .== int 0) $
                                            mbarrierInval barrierAddress
                                        -- Normalize each element, then apply the per-feature scale and bias.
                                        for_ USize thread (.+ int 256) (.< features) $ \column -> do
                                            normalized <- define (Const F32) ((input ! (offset .+ column) .- mean ! int 0) .* inverseStddev ! int 0)
                                            output ! (offset .+ column) .= normalized .* gamma ! column .+ beta ! column
                            |]
                     )
        generated `shouldBe` expected

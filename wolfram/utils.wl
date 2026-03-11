(* ::Package:: *)

(* ::Section:: *)
(*Utility Functions for Mean Field Games*)

BeginPackage["MFGLib`Utils`"];

MeanFieldFromPolicy::usage = "MeanFieldFromPolicy[pi, env] computes the mean-field L = \[CapitalGamma](\[Pi]) corresponding to the policy \[Pi]. pi is expected to be a list of conditional probability distributions over actions given states for each time step. env must provide T, mu0, and a prob[t, L_t] function.";
PolicyFromMeanField::usage = "PolicyFromMeanField[L, env, tol] computes the policy \[Pi] = \[CapitalPi](L) corresponding to the mean field L. L is expected to be a list of joint probability distributions over states and actions for each time step.";
UtilsSanityCheck::usage = "UtilsSanityCheck[] runs a round-trip consistency check on a simple toy environment, verifying MeanFieldFromPolicy <-> PolicyFromMeanField consistency.";

Begin["`Private`"];

(* Helpers for dimensions *)
UnboxDims[x_] := If[IntegerQ[x], {x}, x];
NumStates[env_] := Times @@ UnboxDims[env["S"]];
NumActions[env_] := Times @@ UnboxDims[env["A"]];

MeanFieldFromPolicy[pi_, env_] := Module[
    {T, S, A, numStates, numActions, mu0, piFlat, L, t, Lt, Pt, muNext},

    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    mu0 = Flatten[env["mu0"]];

    piFlat = ArrayReshape[pi, {T + 1, numStates, numActions}];
    L = ConstantArray[0.0, {T + 1, numStates, numActions}];

    (* Initial mean field *)
    L[[1]] = mu0 * piFlat[[1]];

    For[t = 1, t <= T, t++,
        Lt = ArrayReshape[L[[t]], Join[S, A]];
        Pt = ArrayReshape[env["prob"][t - 1, Lt], {numStates, numStates, numActions}];

        muNext = Table[
            Sum[L[[t, srcS, srcA]] * Pt[[dstS, srcS, srcA]],
                {srcS, 1, numStates}, {srcA, 1, numActions}],
            {dstS, 1, numStates}
        ];

        L[[t + 1]] = piFlat[[t + 1]] * muNext;
    ];

    ArrayReshape[L, Join[{T + 1}, S, A]]
];

PolicyFromMeanField[L_, env_, tol_: Null] := Module[
    {S, A, numStates, numActions, LocalL, sums, pi},

    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    LocalL = ArrayReshape[L, {Length[L], numStates, numActions}];

    If[tol =!= Null,
        LocalL = Replace[LocalL, x_ /; Abs[x] <= tol -> 0.0, {3}];
    ];

    sums = Total[LocalL, {-1}];

    pi = Quiet[MapThread[#1/#2 &, {LocalL, sums}, 2]] /. {
        Indeterminate -> 1.0/numActions,
        ComplexInfinity -> 1.0/numActions,
        DirectedInfinity[_] -> 1.0/numActions
    };

    ArrayReshape[pi, Join[{Length[L]}, S, A]]
];

(* Sanity check snippet: verifies MeanFieldFromPolicy <-> PolicyFromMeanField consistency on a simple toy environment. *)
UtilsSanityCheck[] := Module[
    {env, pi, L, pi2},

    env = <|
        "T" -> 1,
        "S" -> {2},
        "A" -> {2},
        "mu0" -> {1/2, 1/2},
        "prob" -> Function[{t, Lt}, Table[If[dst == src, 1., 0.], {dst, 2}, {src, 2}, {a, 2}]],
        "reward" -> Function[{t, Lt}, ConstantArray[0., {2, 2}]]
    |>;

    pi = {
        {{1/2, 1/2}, {1/2, 1/2}},
        {{1., 0.}, {0., 1.}}
    };

    L = MeanFieldFromPolicy[pi, env];
    pi2 = PolicyFromMeanField[L, env];

    Print["pi = ", pi];
    Print["L  = ", L];
    Print["pi2= ", pi2];
    Print["max abs diff = ", Max[Abs[pi2 - pi]]];

    pi2
];

End[];
EndPackage[];

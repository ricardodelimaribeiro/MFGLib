(* ::Package:: *)

(* ::Section:: *)
(*Fictitious Play Algorithm for Mean Field Games*)

BeginPackage["MFGLib`Algorithms`FictitiousPlay`"];

FictitiousPlay::usage = "FictitiousPlay[env, pi0, maxIter, alpha] runs the Fictitious Play algorithm for the given environment env, starting policy pi0, for maxIter iterations. \nIf alpha is 0.0, the learning rate at iteration n is 1/(n+1). Otherwise, alpha is used as a constant learning rate.";
QValues::usage = "QValues[env, L] computes Q-values by backward induction given environment env and mean-field trajectory L. Returns a tensor of shape {T+1, numStates, numActions}.";
Exploitability::usage = "Exploitability[pi, env] computes the exploitability of policy pi: the gap between the optimal value and the policy value under the mean field induced by pi.";

Begin["`Private`"];

Needs["MFGLib`Utils`"];

UnboxDims[x_] := If[IntegerQ[x], {x}, x];
NumStates[env_] := Times @@ UnboxDims[env["S"]];
NumActions[env_] := Times @@ UnboxDims[env["A"]];

TransitionProbabilities[env_, t_, Lt_] := Module[
    {S, A, numStates, numActions, pt, perm},
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    pt = env["prob"][t, Lt];
    (* pt has shape {dst states..., src states..., actions...} *)
    perm = Join[
        Range[Length[S] + 1, 2*Length[S]],
        Range[2*Length[S] + 1, 2*Length[S] + Length[A]],
        Range[1, Length[S]]
    ];
    pt = Transpose[pt, perm];
    ArrayReshape[pt, {numStates*numActions, numStates}]
];

QValues[env_, L_] := Module[
    {T, S, A, numStates, numActions, q, t, reward, maxQ, trans, future},
    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    q = ConstantArray[0.0, {T + 1, numStates, numActions}];
    q[[T + 1]] = ArrayReshape[env["reward"][T, L[[T + 1]]], {numStates, numActions}];

    For[t = T, t >= 1, t--,
        reward = ArrayReshape[env["reward"][t - 1, L[[t]]], {numStates, numActions}];
        maxQ = Max /@ ArrayReshape[q[[t + 1]], {numStates, numActions}];
        trans = TransitionProbabilities[env, t - 1, L[[t]]];
        future = ArrayReshape[trans . maxQ, {numStates, numActions}];
        q[[t]] = reward + future;
    ];

    q
];

Exploitability[pi_, env_] := Module[
    {T, S, A, numStates, numActions, L, Q, Q0, piFlat0, mu0},
    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    L     = MeanFieldFromPolicy[pi, env];
    Q     = QValues[env, L];
    Q0    = ArrayReshape[Q[[1]], {numStates, numActions}];
    piFlat0 = ArrayReshape[pi[[1]], {numStates, numActions}];
    mu0   = Flatten[env["mu0"]];

    (* V_opt = E_{s~mu0}[max_a Q(0,s,a)]  *)
    (* V_pi  = E_{s~mu0}[sum_a pi(0,s,a)*Q(0,s,a)] *)
    Total[mu0 * (Max /@ Q0)] - Total[mu0 * Total[piFlat0 * Q0, {2}]]
];

GreedyPolicy[env_, L_] := Module[
    {T, S, A, numStates, numActions, q, pi, t, qFlat, maxPerState, mask, count},

    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    q = QValues[env, L];
    pi = Table[0.0, {T + 1}, {numStates}, {numActions}];

    For[t = 1, t <= T + 1, t++,
        qFlat = ArrayReshape[q[[t]], {numStates, numActions}];
        maxPerState = Max /@ qFlat;
        mask = Boole[MapThread[Function[{row, m}, Thread[Equal[row, m]]], {qFlat, maxPerState}]];
        count = Total[mask, {2}];
        pi[[t]] = ArrayReshape[
            mask / Transpose[ConstantArray[count, numActions]],
            Join[S, A]
        ];
    ];

    pi
];

FictitiousPlay[env_, pi0_, maxIter_Integer, alpha_Real:0.0] := Module[
    {pi = pi0, L, piBR, LBR, mu, muBR, alphai, numer, denom, i,
     T, S, A, numStates, numActions, muExp, muBRExp, piReshaped, piBRReshaped},

    T = env["T"];
    S = UnboxDims[env["S"]];
    A = UnboxDims[env["A"]];
    numStates = Times @@ S;
    numActions = Times @@ A;

    For[i = 0, i < maxIter, i++,
        L = MeanFieldFromPolicy[pi, env];
        piBR = GreedyPolicy[env, L];
        LBR = MeanFieldFromPolicy[piBR, env];

        piReshaped = ArrayReshape[pi, {T + 1, numStates, numActions}];
        piBRReshaped = ArrayReshape[piBR, {T + 1, numStates, numActions}];

        mu = Total[ArrayReshape[L, {T + 1, numStates, numActions}], {3}];
        muBR = Total[ArrayReshape[LBR, {T + 1, numStates, numActions}], {3}];

        muExp = Map[ConstantArray[#, numActions] &, mu, {2}];
        muBRExp = Map[ConstantArray[#, numActions] &, muBR, {2}];

        alphai = If[alpha == 0.0, 1.0/(i + 2.0), alpha];

        numer = (1 - alphai) * muExp * piReshaped + alphai * muBRExp * piBRReshaped;
        denom = (1 - alphai) * muExp + alphai * muBRExp;

        piReshaped = Quiet[numer/denom] /. {
            Indeterminate -> 1.0/numActions,
            ComplexInfinity -> 1.0/numActions,
            DirectedInfinity[_] -> 1.0/numActions
        };

        pi = ArrayReshape[piReshaped, Join[{T + 1}, S, A]];
    ];

    pi
];

End[];
EndPackage[];

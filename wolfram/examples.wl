(* ::Package:: *)

(*# MFGLib Wolfram Examples

  This file provides a small notebook-style set of examples that
  demonstrate the Wolfram implementations of the MFGLib mean-field
  utilities and fictitious play algorithm.
*)



baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    NotebookDirectory[]
];

Get[FileNameJoin[{baseDir, "utils.wl"}]];

(* Load the utility package and run a basic sanity check *)
UtilsSanityCheck[]


(* Run a small fictitious play loop using the toy env defined in UtilsSanityCheck.
   This demonstrates convergence of the policy for a trivial setup.
*)
Needs["MFGLib`Algorithms`FictitiousPlay`"];

(* Reuse the same toy env and an initial policy. *)
env = <|
    "T" -> 1,
    "S" -> {2},
    "A" -> {2},
    "mu0" -> {1/2, 1/2},
    "prob" -> Function[{t, Lt}, Table[If[dst == src, 1., 0.], {dst, 2}, {src, 2}, {a, 2}]],
    "reward" -> Function[{t, Lt}, ConstantArray[0., {2, 2}]]
|>;

pi0 = {
  {{1/2, 1/2}, {1/2, 1/2}},
  {{1., 0.}, {0., 1.}}
};

piFinal = FictitiousPlay[env, pi0, 5];
Print["Final policy (after 5 iterations): ", piFinal];

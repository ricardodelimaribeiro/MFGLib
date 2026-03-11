(* ::Package:: *)

(*
  benchmark.wl
  ------------
  Benchmarks FictitiousPlay on the four Bench-MFG environments using
  the Wolfram implementation.  Appends one JSON record per environment
  to wolfram/benchmark_history.jsonl and prints a summary table.

  Usage:
    wolframscript -file wolfram/benchmark.wl
*)

baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    "/Users/ribeirrd/Documents/GitHub/MFGLib/wolfram"
];
repoDir = ParentDirectory[baseDir];

Get[FileNameJoin[{baseDir, "utils.wl"}]];
Get[FileNameJoin[{baseDir, "fictitious_play.wl"}]];
Get[FileNameJoin[{baseDir, "environments.wl"}]];

historyFile = FileNameJoin[{baseDir, "benchmark_history.jsonl"}];

(* ------------------------------------------------------------------ *)
(* Git commit hash                                                     *)
(* ------------------------------------------------------------------ *)
gitCommit = Quiet[Check[
    StringTrim[RunProcess[{"git", "-C", repoDir,
        "rev-parse", "--short", "HEAD"}, "StandardOutput"]],
    "unknown"
]];

timestamp = DateString[{"Year", "-", "Month", "-", "Day", "T",
                         "Hour", ":", "Minute", ":", "Second"}];

(* ------------------------------------------------------------------ *)
(* Environments to benchmark                                           *)
(* ------------------------------------------------------------------ *)
benchEnvs = {
    {"ContractionGame", "T=5 S=2 A=2",   ContractionGameEnv[5],          2, 2},
    {"RPS",             "T=5 S=3 A=3",   RockPaperScissorsEnv[5],        3, 3},
    {"LasryLions",      "T=5 S=10 A=3",  LasryLionsChainEnv[5, 10],     10, 3},
    {"NoInteraction",   "T=5 S=10 A=3",  NoInteractionEnv[5, 10],       10, 3},
    {"LasryLions",      "T=10 S=20 A=3", LasryLionsChainEnv[10, 20],    20, 3},
    {"NoInteraction",   "T=10 S=20 A=3", NoInteractionEnv[10, 20],      20, 3}
};

nWarmup  = 3;
nTimingIters = 20;   (* for ms/iter measurement *)
nConvIters   = 50;   (* for exploitability measurement *)

(* ------------------------------------------------------------------ *)
(* Run and record                                                      *)
(* ------------------------------------------------------------------ *)
results = {};

Print["Wolfram FictitiousPlay Benchmark  [", timestamp, "  commit:", gitCommit, "]"];
Print[StringRepeat["-", 75]];
Print[StringPadRight["Env (config)", 28],
      StringPadLeft["ms/iter", 12],
      StringPadLeft["expl@" <> ToString[nConvIters], 18],
      "  notes"];
Print[StringRepeat["-", 75]];

Do[
    {envName, config, env, nS, nA} = spec;
    T = env["T"];
    pi0 = ConstantArray[1.0 / nA, {T + 1, nS, nA}];

    (* warmup *)
    Do[MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, 1], {nWarmup}];

    (* timing: run nTimingIters individual steps *)
    elapsed = AbsoluteTiming[
        Do[MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, 1], {nTimingIters}];
    ][[1]];
    msPerIter = elapsed * 1000.0 / nTimingIters;

    (* convergence: run nConvIters and measure exploitability *)
    piFinal = MFGLib`Algorithms`FictitiousPlay`FictitiousPlay[env, pi0, nConvIters];
    expl    = MFGLib`Algorithms`FictitiousPlay`Exploitability[piFinal, env];

    record = <|
        "timestamp"      -> timestamp,
        "git_commit"     -> gitCommit,
        "runtime"        -> "wolfram",
        "env"            -> envName,
        "config"         -> config,
        "T"              -> T,
        "nS"             -> nS,
        "nA"             -> nA,
        "n_timing_iters" -> nTimingIters,
        "n_conv_iters"   -> nConvIters,
        "ms_per_iter"    -> N[msPerIter, 6],
        "exploitability" -> N[expl, 6]
    |>;

    AppendTo[results, record];

    (* append to history file as a raw JSON line *)
    With[{s = OpenAppend[historyFile]},
        WriteString[s, ExportString[record, "JSON", "Compact" -> True] <> "\n"];
        Close[s]
    ];

    Print[StringPadRight[envName <> " (" <> config <> ")", 28],
          StringPadLeft[ToString[NumberForm[msPerIter, {5, 2}]], 12],
          StringPadLeft[ToString[NumberForm[N[expl, 4], {6, 4}]], 18]];
, {spec, benchEnvs}];

Print[StringRepeat["-", 75]];
Print["Results appended to: ", historyFile];

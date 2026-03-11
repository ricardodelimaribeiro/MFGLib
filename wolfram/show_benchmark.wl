(* ::Package:: *)

(*
  show_benchmark.wl
  -----------------
  Reads wolfram/benchmark_history.jsonl and prints a comparison table
  of the most recent Wolfram vs Python run for each (env, config) pair,
  plus a full history table.

  Usage:
    wolframscript -file wolfram/show_benchmark.wl
*)

baseDir = If[$InputFileName =!= "",
    DirectoryName[$InputFileName],
    "/Users/ribeirrd/Documents/GitHub/MFGLib/wolfram"
];
historyFile = FileNameJoin[{baseDir, "benchmark_history.jsonl"}];

(* ------------------------------------------------------------------ *)
(* Load history                                                        *)
(* ------------------------------------------------------------------ *)
lines = Select[ReadList[historyFile, String], StringLength[#] > 2 &];
records = ImportString[#, "RawJSON"] & /@ lines;

If[Length[records] == 0,
    Print["No benchmark history found in ", historyFile];
    Exit[]
];

(* ------------------------------------------------------------------ *)
(* Latest-run comparison table (most recent Wolfram + Python per env) *)
(* ------------------------------------------------------------------ *)

latestByKey[rt_] := Module[{recs, grouped},
    recs = Select[records, #["runtime"] == rt &];
    (* group by (env, config), keep last record *)
    grouped = GroupBy[recs, {#["env"], #["config"]} &];
    Association[Map[Last, grouped, {1}]]
];

wfLatest = latestByKey["wolfram"];
pyLatest = latestByKey["python"];

allKeys = Union[Keys[wfLatest], Keys[pyLatest]];

Print[""];
Print["=== Latest Run Comparison: Wolfram vs Python ==="];
Print[StringRepeat["-", 80]];
Print[StringPadRight["Env (config)", 30],
      StringPadLeft["WF ms/iter", 13],
      StringPadLeft["PY ms/iter", 13],
      StringPadLeft["Speedup", 10],
      StringPadLeft["WF expl", 12],
      StringPadLeft["PY expl", 12]];
Print[StringRepeat["-", 80]];

Do[
    {envName, cfg} = key;
    wf = Lookup[wfLatest, Key[key], Missing["notfound"]];
    py = Lookup[pyLatest, Key[key], Missing["notfound"]];

    wfMs   = If[MissingQ[wf], "—", ToString[NumberForm[N[wf["ms_per_iter"]], {5,2}]]];
    pyMs   = If[MissingQ[py], "—", ToString[NumberForm[N[py["ms_per_iter"]], {5,2}]]];
    wfExpl = If[MissingQ[wf], "—", ToString[NumberForm[N[wf["exploitability"]], {5,4}]]];
    pyExpl = If[MissingQ[py], "—", ToString[NumberForm[N[py["exploitability"]], {5,4}]]];

    speedup = If[MissingQ[wf] || MissingQ[py], "—",
        With[{r = N[py["ms_per_iter"]] / N[wf["ms_per_iter"]]},
            If[r >= 1,
                ToString[NumberForm[r, {4,2}]] <> "x  WF faster",
                ToString[NumberForm[1/r, {4,2}]] <> "x  PY faster"]]];

    Print[StringPadRight[envName <> " (" <> cfg <> ")", 30],
          StringPadLeft[wfMs,    13],
          StringPadLeft[pyMs,    13],
          StringPadLeft[speedup, 10],
          StringPadLeft[wfExpl,  12],
          StringPadLeft[pyExpl,  12]];

, {key, allKeys}];
Print[StringRepeat["-", 80]];

(* ------------------------------------------------------------------ *)
(* Full history table                                                  *)
(* ------------------------------------------------------------------ *)

Print[""];
Print["=== Full Benchmark History (", Length[records], " runs) ==="];
Print[StringRepeat["-", 90]];
Print[StringPadRight["Timestamp",          20],
      StringPadRight["Runtime",  10],
      StringPadRight["Commit",    9],
      StringPadRight["Env",      16],
      StringPadRight["Config",   16],
      StringPadLeft["ms/iter",   10],
      StringPadLeft["expl",      12]];
Print[StringRepeat["-", 90]];

Do[
    r = records[[i]];
    Print[StringPadRight[r["timestamp"],         20],
          StringPadRight[r["runtime"],            10],
          StringPadRight[r["git_commit"],          9],
          StringPadRight[r["env"],                16],
          StringPadRight[r["config"],             16],
          StringPadLeft[ToString[NumberForm[N[r["ms_per_iter"]], {5,2}]],  10],
          StringPadLeft[ToString[NumberForm[N[r["exploitability"]], {5,4}]], 12]];
, {i, Length[records]}];
Print[StringRepeat["-", 90]];

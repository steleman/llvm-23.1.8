; "loop-unroll-and-jam-forced", which is in the default pipeline in front of
; the vectorizer, takes only the loops that ask for it ("#pragma
; unroll_and_jam" in Clang), and a loop that has been unrolled and jammed is
; not taken a second time. The loops are those of pragma.ll.
;
; RUN: opt -passes=loop-unroll-and-jam-forced -unroll-runtime -S \
; RUN:   < %S/pragma.ll | FileCheck %s
; Twice is the same as once.
; RUN: opt -passes='loop-unroll-and-jam-forced,loop-unroll-and-jam-forced' \
; RUN:   -unroll-runtime -S < %S/pragma.ll | FileCheck %s

; No pragma: left alone, where the pass itself unrolls and jams it.
; CHECK-LABEL: define void @test1(
; CHECK-NOT: for.outer.epil:
; CHECK: ret void

; CHECK-LABEL: define void @nounroll_and_jam(
; CHECK-NOT: for.outer.epil:
; CHECK: ret void

; #pragma unroll_and_jam(8): eight loads in the loop and one in what is left
; over, also when the pass has run twice.
; CHECK-LABEL: define void @unroll_and_jam_count(
; CHECK: for.outer.epil:
; CHECK: ret void

; #pragma unroll_and_jam
; CHECK-LABEL: define void @unroll_and_jam(
; CHECK-COUNT-9: = load i32
; CHECK-NOT: = load i32
; CHECK: ret void

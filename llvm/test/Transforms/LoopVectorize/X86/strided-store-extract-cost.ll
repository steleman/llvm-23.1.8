; A store to every second 64-bit element, where there are no scatters: the
; two elements of a vector are stored one by one. Each store takes its
; element from the vector register (movq, movhps), which
; -x86-fold-extract-into-store-cost tells the cost model; without it an
; extraction is counted for each and the loop is left scalar.
;
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=corei7-avx \
; RUN:   -x86-fold-extract-into-store-cost -S %s | FileCheck %s --check-prefix=FOLD
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=corei7-avx \
; RUN:   -S %s | FileCheck %s --check-prefix=NOFOLD
; With scatters nothing changes.
; RUN: opt -passes=loop-vectorize -mtriple=x86_64-unknown-linux-gnu -mcpu=skylake-avx512 \
; RUN:   -x86-fold-extract-into-store-cost -S %s | FileCheck %s --check-prefix=SCATTER

; FOLD-LABEL: @flip(
; FOLD: vector.body:
; FOLD: xor <2 x i64>
; FOLD: extractelement <2 x i64>
; FOLD: store i64

; NOFOLD-LABEL: @flip(
; NOFOLD-NOT: vector.body:

; SCATTER-LABEL: @flip(
; SCATTER: vector.body:

define void @flip(ptr %p, i64 %n, i64 %mask, i64 %bit) {
entry:
  %empty = icmp eq i64 %n, 0
  br i1 %empty, label %exit, label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %next, %loop ]
  %node = getelementptr inbounds [16 x i8], ptr %p, i64 %i
  %state = getelementptr inbounds i8, ptr %node, i64 8
  %v = load i64, ptr %state, align 8
  %a = and i64 %v, %mask
  %c = icmp eq i64 %a, 0
  %x = select i1 %c, i64 0, i64 %bit
  %r = xor i64 %v, %x
  store i64 %r, ptr %state, align 8
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

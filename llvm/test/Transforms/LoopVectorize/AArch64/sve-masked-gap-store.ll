; A store to one field of every 16-byte record, for scalable vectors. It is
; done as a contiguous masked store of the interleaved vector, with a mask
; that is false for the field that is not stored, and not as a scatter.
; With vectors of 256 bits (neoverse-v1) that is cheaper than NEON; with
; 128 bits (neoverse-v2) NEON stays the choice.
;
; RUN: opt -passes=loop-vectorize -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v1 \
; RUN:   -S %s | FileCheck %s --check-prefix=WIDE
; RUN: opt -passes=loop-vectorize -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v2 \
; RUN:   -aarch64-fold-extract-into-store-cost -S %s | FileCheck %s --check-prefix=NEON
; RUN: opt -passes=loop-vectorize -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v1 \
; RUN:   -aarch64-sve-masked-gap-stores=0 -S %s | FileCheck %s --check-prefix=OFF
; The mask stays a mask through the passes after the vectorizer, and the
; backend takes it.
; RUN: opt -passes='loop-vectorize,vector-combine,instcombine' \
; RUN:   -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v1 -S %s \
; RUN:   | FileCheck %s --check-prefix=MASK
; RUN: opt -passes='loop-vectorize,vector-combine,instcombine' \
; RUN:   -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v1 -S %s \
; RUN:   | llc -mtriple=aarch64-unknown-linux-gnu -mcpu=neoverse-v1 -o - \
; RUN:   | FileCheck %s --check-prefix=ASM

; WIDE-LABEL: @flip(
; WIDE: vector.body:
; WIDE: call { <vscale x 2 x i64>, <vscale x 2 x i64> } @llvm.vector.deinterleave2.nxv4i64(
; WIDE: call <vscale x 4 x i64> @llvm.vector.interleave2.nxv4i64(<vscale x 2 x i64> {{%.*}}, <vscale x 2 x i64> poison)
; WIDE: call <vscale x 4 x i1> @llvm.vector.interleave2.nxv4i1(<vscale x 2 x i1> splat (i1 true), <vscale x 2 x i1> zeroinitializer)
; WIDE: call void @llvm.masked.store.nxv4i64.p0(<vscale x 4 x i64> {{%.*}}, ptr align 8 {{%.*}}, <vscale x 4 x i1> {{%.*}})
; WIDE-NOT: masked.scatter

; NEON-LABEL: @flip(
; NEON: vector.body:
; NEON: xor <2 x i64>
; NEON-NOT: vscale

; OFF-LABEL: @flip(
; OFF-NOT: masked.store

; MASK-LABEL: @flip(
; MASK: @llvm.masked.store.nxv4i64.p0(
; MASK-NOT: i2

; ASM-LABEL: flip:
; ASM: ld2d
; ASM: zip1
; ASM: zip2
; ASM: st1d
; ASM: st1d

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

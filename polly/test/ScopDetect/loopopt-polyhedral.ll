; "#pragma loopopt polyhedral" and "nopolyhedral" as loop metadata.
;
; Every loop is a region for Polly by default.
; RUN: opt %loadNPMPolly '-passes=polly-custom<detect>' -polly-print-detect -disable-output < %s 2>&1 | FileCheck %s --check-prefix=ALL
; With -polly-only-marked, which is how Polly runs when -polly is not given,
; only the loop that asks is taken.
; RUN: opt %loadNPMPolly '-passes=polly-custom<detect>' -polly-only-marked -polly-print-detect -disable-output < %s 2>&1 | FileCheck %s --check-prefix=MARKED
; What is in the default pipeline without -polly runs Polly on a function
; that has a loop which asks, and no pass at all on the others.
; RUN: opt %loadNPMPolly -passes=polly-marked-loops -debug-pass-manager -disable-output < %s 2>&1 | FileCheck %s --check-prefix=PASSES

; void asks(long A[], long B[], long N) {
; #pragma loopopt polyhedral
;   for (long i = 0; i < N; ++i) A[i] = i;
;   for (long i = 0; i < N; ++i) B[i] = i;
; }
; void refuses(long A[], long N) {
; #pragma loopopt nopolyhedral
;   for (long i = 0; i < N; ++i) A[i] = i;
; }

; ALL: Detected Scops in Function asks
; ALL-NEXT: Valid Region for Scop: for.a => exit
; ALL: Detected Scops in Function refuses
; ALL-NOT: Valid Region
; ALL: Detected Scops in Function plain
; ALL-NEXT: Valid Region for Scop: for.i => exit

; MARKED: Detected Scops in Function asks
; MARKED-NEXT: Valid Region for Scop: for.a => for.b
; MARKED: Detected Scops in Function refuses
; MARKED-NOT: Valid Region
; MARKED: Detected Scops in Function plain
; MARKED-NOT: Valid Region

; PASSES: Running pass: polly::PollyFunctionPass on asks
; PASSES-NOT: on refuses
; PASSES-NOT: on plain

target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v64:64:64-v128:128:128-a0:0:64-s0:64:64-f80:128:128"

define void @asks(ptr noalias %A, ptr noalias %B, i64 %N) nounwind {
entry:
  %guard = icmp sgt i64 %N, 0
  br i1 %guard, label %for.a, label %exit

for.a:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.a ]
  %pa = getelementptr i64, ptr %A, i64 %i
  store i64 %i, ptr %pa
  %i.next = add nuw nsw i64 %i, 1
  %ca = icmp eq i64 %i.next, %N
  br i1 %ca, label %mid, label %for.a, !llvm.loop !0

mid:
  br label %for.b

for.b:
  %j = phi i64 [ 0, %mid ], [ %j.next, %for.b ]
  %pb = getelementptr i64, ptr %B, i64 %j
  store i64 %j, ptr %pb
  %j.next = add nuw nsw i64 %j, 1
  %cb = icmp eq i64 %j.next, %N
  br i1 %cb, label %exit, label %for.b

exit:
  ret void
}

define void @refuses(ptr %A, i64 %N) nounwind {
entry:
  %guard = icmp sgt i64 %N, 0
  br i1 %guard, label %for.i, label %exit

for.i:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.i ]
  %p = getelementptr i64, ptr %A, i64 %i
  store i64 %i, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %N
  br i1 %c, label %exit, label %for.i, !llvm.loop !2

exit:
  ret void
}

define void @plain(ptr %A, i64 %N) nounwind {
entry:
  %guard = icmp sgt i64 %N, 0
  br i1 %guard, label %for.i, label %exit

for.i:
  %i = phi i64 [ 0, %entry ], [ %i.next, %for.i ]
  %p = getelementptr i64, ptr %A, i64 %i
  store i64 %i, ptr %p
  %i.next = add nuw nsw i64 %i, 1
  %c = icmp eq i64 %i.next, %N
  br i1 %c, label %exit, label %for.i

exit:
  ret void
}

!0 = distinct !{!0, !1}
!1 = !{!"llvm.loop.polyhedral.enable"}
!2 = distinct !{!2, !3}
!3 = !{!"llvm.loop.polyhedral.disable"}

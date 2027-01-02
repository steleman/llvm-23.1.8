; "#pragma loopopt fuse_group(N)": loops that follow one another and were
; given the same group are fused, and no others.
;
;   void groups(void) {
;   #pragma loopopt fuse_group(1)
;     for (i) a[i] = b[i] * 2.0;
;   #pragma loopopt fuse_group(1)
;     for (i) c[i] = a[i] + 1.0;
;   #pragma loopopt fuse_group(2)
;     for (i) d[i] = c[i] * b[i];
;   }
;
; The pass that is in the pipeline without an option for loop fusion:
; RUN: opt -passes=loop-fusion-groups -S %s | FileCheck %s --check-prefixes=CHECK,GROUPS
; Loop fusion for all loops keeps loops of different groups apart as well,
; and a loop with a group apart from one without:
; RUN: opt -passes=loop-fusion -S %s | FileCheck %s --check-prefixes=CHECK,ALL

; The first two loops are one loop, the third is by itself.
; CHECK-LABEL: define void @groups(
; CHECK: store double %{{.*}}, ptr %arrayidx2
; CHECK-NOT: br i1
; CHECK: store double %{{.*}}, ptr %arrayidx11
; CHECK: br i1
; CHECK: store double %{{.*}}, ptr %arrayidx26
; CHECK: br i1
; CHECK-NOT: br i1
; CHECK: }

; One loop has a group and the other has none: they stay apart.
; CHECK-LABEL: define void @one_without(
; CHECK: br i1
; CHECK: br i1
; CHECK: }

; No groups: only loop fusion for all loops fuses these.
; CHECK-LABEL: define void @none(
; CHECK: br i1
; GROUPS: br i1
; ALL-NOT: br i1
; CHECK: }

; ModuleID = '<stdin>'
@b = local_unnamed_addr global [1000 x double] zeroinitializer, align 16
@a = local_unnamed_addr global [1000 x double] zeroinitializer, align 16
@c = local_unnamed_addr global [1000 x double] zeroinitializer, align 16
@d = local_unnamed_addr global [1000 x double] zeroinitializer, align 16
define void @groups() {
entry:
  br label %for.body
for.body:                                         ; preds = %for.body, %entry
  %indvars.iv = phi i64 [ 0, %entry ], [ %indvars.iv.next, %for.body ]
  %indvars.iv44 = phi i64 [ 0, %entry ], [ %indvars.iv.next45, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %mul = fmul double %0, 2.000000e+00
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv
  store double %mul, ptr %arrayidx2, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %arrayidx9 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv44
  %1 = load double, ptr %arrayidx9, align 8
  %add = fadd double %1, 1.000000e+00
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr @c, i64 %indvars.iv44
  store double %add, ptr %arrayidx11, align 8
  %indvars.iv.next45 = add nuw nsw i64 %indvars.iv44, 1
  %exitcond47.not = icmp eq i64 %indvars.iv.next45, 1000
  br i1 %exitcond47.not, label %for.body19, label %for.body, !llvm.loop !4
for.cond.cleanup18:                               ; preds = %for.body19
  ret void
for.body19:                                       ; preds = %for.body19, %for.body
  %indvars.iv48 = phi i64 [ %indvars.iv.next49, %for.body19 ], [ 0, %for.body ]
  %arrayidx21 = getelementptr inbounds nuw [8 x i8], ptr @c, i64 %indvars.iv48
  %2 = load double, ptr %arrayidx21, align 8
  %arrayidx23 = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv48
  %3 = load double, ptr %arrayidx23, align 8
  %mul24 = fmul double %2, %3
  %arrayidx26 = getelementptr inbounds nuw [8 x i8], ptr @d, i64 %indvars.iv48
  store double %mul24, ptr %arrayidx26, align 8
  %indvars.iv.next49 = add nuw nsw i64 %indvars.iv48, 1
  %exitcond51.not = icmp eq i64 %indvars.iv.next49, 1000
  br i1 %exitcond51.not, label %for.cond.cleanup18, label %for.body19, !llvm.loop !8
}
define void @one_without() {
entry:
  br label %for.body
for.body:                                         ; preds = %for.body, %entry
  %indvars.iv = phi i64 [ 0, %entry ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %mul = fmul double %0, 2.000000e+00
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv
  store double %mul, ptr %arrayidx2, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 1000
  br i1 %exitcond.not, label %for.body7, label %for.body, !llvm.loop !10
for.cond.cleanup6:                                ; preds = %for.body7
  ret void
for.body7:                                        ; preds = %for.body7, %for.body
  %indvars.iv24 = phi i64 [ %indvars.iv.next25, %for.body7 ], [ 0, %for.body ]
  %arrayidx9 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv24
  %1 = load double, ptr %arrayidx9, align 8
  %add = fadd double %1, 1.000000e+00
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr @c, i64 %indvars.iv24
  store double %add, ptr %arrayidx11, align 8
  %indvars.iv.next25 = add nuw nsw i64 %indvars.iv24, 1
  %exitcond27.not = icmp eq i64 %indvars.iv.next25, 1000
  br i1 %exitcond27.not, label %for.cond.cleanup6, label %for.body7, !llvm.loop !12
}
define void @none() {
entry:
  br label %for.body
for.body:                                         ; preds = %for.body, %entry
  %indvars.iv = phi i64 [ 0, %entry ], [ %indvars.iv.next, %for.body ]
  %arrayidx = getelementptr inbounds nuw [8 x i8], ptr @b, i64 %indvars.iv
  %0 = load double, ptr %arrayidx, align 8
  %mul = fmul double %0, 2.000000e+00
  %arrayidx2 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv
  store double %mul, ptr %arrayidx2, align 8
  %indvars.iv.next = add nuw nsw i64 %indvars.iv, 1
  %exitcond.not = icmp eq i64 %indvars.iv.next, 1000
  br i1 %exitcond.not, label %for.body7, label %for.body, !llvm.loop !13
for.cond.cleanup6:                                ; preds = %for.body7
  ret void
for.body7:                                        ; preds = %for.body7, %for.body
  %indvars.iv24 = phi i64 [ %indvars.iv.next25, %for.body7 ], [ 0, %for.body ]
  %arrayidx9 = getelementptr inbounds nuw [8 x i8], ptr @a, i64 %indvars.iv24
  %1 = load double, ptr %arrayidx9, align 8
  %add = fadd double %1, 1.000000e+00
  %arrayidx11 = getelementptr inbounds nuw [8 x i8], ptr @c, i64 %indvars.iv24
  store double %add, ptr %arrayidx11, align 8
  %indvars.iv.next25 = add nuw nsw i64 %indvars.iv24, 1
  %exitcond27.not = icmp eq i64 %indvars.iv.next25, 1000
  br i1 %exitcond27.not, label %for.cond.cleanup6, label %for.body7, !llvm.loop !14
}
!4 = distinct !{!4, !5, !6, !7}
!5 = !{!"llvm.loop.mustprogress"}
!6 = !{!"llvm.loop.fuse.group", i32 1}
!7 = !{!"llvm.loop.unroll.disable"}
!8 = distinct !{!8, !5, !9, !7}
!9 = !{!"llvm.loop.fuse.group", i32 2}
!10 = distinct !{!10, !5, !11, !7}
!11 = !{!"llvm.loop.fuse.group", i32 7}
!12 = distinct !{!12, !5, !7}
!13 = distinct !{!13, !5, !7}
!14 = distinct !{!14, !5, !7}

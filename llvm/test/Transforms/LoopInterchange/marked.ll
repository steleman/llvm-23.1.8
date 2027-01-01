; What a loop nest says of itself, "#pragma loopopt interchange" and
; "nointerchange" in Clang: "loop-interchange-marked", which is in the default
; pipeline where loop interchange itself is not, takes only the nests that
; ask; a nest that refuses is taken by neither pass.
;
; RUN: opt -passes=loop-interchange-marked -cache-line-size=64 -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,MARKED
; RUN: opt -passes=loop-interchange -cache-line-size=64 -S %s \
; RUN:   | FileCheck %s --check-prefixes=CHECK,ALL

; An interchanged nest has its sum in memory, in the innermost loop.
; CHECK-LABEL: define void @marked(
; CHECK-NOT: phi double
; CHECK: ret void

; CHECK-LABEL: define void @plain(
; MARKED: phi double
; ALL-NOT: phi double
; CHECK: ret void

; CHECK-LABEL: define void @refused(
; CHECK: phi double

@A = global [100 x [100 x double]] zeroinitializer, align 16
@B = global [100 x [100 x double]] zeroinitializer, align 16
@C = global [100 x [100 x double]] zeroinitializer, align 16
@D = global [100 x [100 x double]] zeroinitializer, align 16

define void @marked() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc22
  %i.012 = phi i32 [ 0, %entry ], [ %inc23, %for.inc22 ]
  %idxprom = zext nneg i32 %i.012 to i64
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @A, i64 %idxprom
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @C, i64 %idxprom
  br label %for.cond5.preheader

for.cond5.preheader:                              ; preds = %for.cond1.preheader, %for.inc19
  %j.011 = phi i32 [ 0, %for.cond1.preheader ], [ %inc20, %for.inc19 ]
  %idxprom13 = zext nneg i32 %j.011 to i64
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @B, i64 %idxprom13
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %idxprom13
  %arrayidx18.promoted = load double, ptr %arrayidx18, align 8
  br label %for.body8

for.body8:                                        ; preds = %for.cond5.preheader, %for.body8
  %0 = phi double [ %arrayidx18.promoted, %for.cond5.preheader ], [ %add, %for.body8 ]
  %k.010 = phi i32 [ 0, %for.cond5.preheader ], [ %inc, %for.body8 ]
  %idxprom9 = zext nneg i32 %k.010 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %idxprom9
  %1 = load double, ptr %arrayidx10, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %idxprom9
  %2 = load double, ptr %gep, align 8
  %mul = fmul double %1, %2
  %add = fadd double %0, %mul
  %inc = add nuw nsw i32 %k.010, 1
  %cmp6 = icmp samesign ult i32 %k.010, 99
  br i1 %cmp6, label %for.body8, label %for.inc19, !llvm.loop !11

for.inc19:                                        ; preds = %for.body8
  store double %add, ptr %arrayidx18, align 8
  %inc20 = add nuw nsw i32 %j.011, 1
  %cmp2 = icmp samesign ult i32 %j.011, 99
  br i1 %cmp2, label %for.cond5.preheader, label %for.inc22, !llvm.loop !13

for.inc22:                                        ; preds = %for.inc19
  %inc23 = add nuw nsw i32 %i.012, 1
  %cmp = icmp samesign ult i32 %i.012, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end24, !llvm.loop !14

for.end24:                                        ; preds = %for.inc22
  ret void
}

declare void @llvm.lifetime.start.p0(ptr captures(none))

declare void @llvm.lifetime.end.p0(ptr captures(none))

define void @plain() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc22
  %i.012 = phi i32 [ 0, %entry ], [ %inc23, %for.inc22 ]
  %idxprom = zext nneg i32 %i.012 to i64
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @A, i64 %idxprom
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @D, i64 %idxprom
  br label %for.cond5.preheader

for.cond5.preheader:                              ; preds = %for.cond1.preheader, %for.inc19
  %j.011 = phi i32 [ 0, %for.cond1.preheader ], [ %inc20, %for.inc19 ]
  %idxprom13 = zext nneg i32 %j.011 to i64
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @B, i64 %idxprom13
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %idxprom13
  %arrayidx18.promoted = load double, ptr %arrayidx18, align 8
  br label %for.body8

for.body8:                                        ; preds = %for.cond5.preheader, %for.body8
  %0 = phi double [ %arrayidx18.promoted, %for.cond5.preheader ], [ %add, %for.body8 ]
  %k.010 = phi i32 [ 0, %for.cond5.preheader ], [ %inc, %for.body8 ]
  %idxprom9 = zext nneg i32 %k.010 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %idxprom9
  %1 = load double, ptr %arrayidx10, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %idxprom9
  %2 = load double, ptr %gep, align 8
  %mul = fmul double %1, %2
  %add = fadd double %0, %mul
  %inc = add nuw nsw i32 %k.010, 1
  %cmp6 = icmp samesign ult i32 %k.010, 99
  br i1 %cmp6, label %for.body8, label %for.inc19, !llvm.loop !16

for.inc19:                                        ; preds = %for.body8
  store double %add, ptr %arrayidx18, align 8
  %inc20 = add nuw nsw i32 %j.011, 1
  %cmp2 = icmp samesign ult i32 %j.011, 99
  br i1 %cmp2, label %for.cond5.preheader, label %for.inc22, !llvm.loop !17

for.inc22:                                        ; preds = %for.inc19
  %inc23 = add nuw nsw i32 %i.012, 1
  %cmp = icmp samesign ult i32 %i.012, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end24, !llvm.loop !18

for.end24:                                        ; preds = %for.inc22
  ret void
}

define void @refused() {
entry:
  br label %for.cond1.preheader

for.cond1.preheader:                              ; preds = %entry, %for.inc22
  %i.012 = phi i32 [ 0, %entry ], [ %inc23, %for.inc22 ]
  %idxprom = zext nneg i32 %i.012 to i64
  %arrayidx = getelementptr inbounds nuw [800 x i8], ptr @A, i64 %idxprom
  %arrayidx16 = getelementptr inbounds nuw [800 x i8], ptr @D, i64 %idxprom
  br label %for.cond5.preheader

for.cond5.preheader:                              ; preds = %for.cond1.preheader, %for.inc19
  %j.011 = phi i32 [ 0, %for.cond1.preheader ], [ %inc20, %for.inc19 ]
  %idxprom13 = zext nneg i32 %j.011 to i64
  %invariant.gep = getelementptr inbounds nuw [8 x i8], ptr @B, i64 %idxprom13
  %arrayidx18 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx16, i64 %idxprom13
  %arrayidx18.promoted = load double, ptr %arrayidx18, align 8
  br label %for.body8

for.body8:                                        ; preds = %for.cond5.preheader, %for.body8
  %0 = phi double [ %arrayidx18.promoted, %for.cond5.preheader ], [ %add, %for.body8 ]
  %k.010 = phi i32 [ 0, %for.cond5.preheader ], [ %inc, %for.body8 ]
  %idxprom9 = zext nneg i32 %k.010 to i64
  %arrayidx10 = getelementptr inbounds nuw [8 x i8], ptr %arrayidx, i64 %idxprom9
  %1 = load double, ptr %arrayidx10, align 8
  %gep = getelementptr inbounds nuw [800 x i8], ptr %invariant.gep, i64 %idxprom9
  %2 = load double, ptr %gep, align 8
  %mul = fmul double %1, %2
  %add = fadd double %0, %mul
  %inc = add nuw nsw i32 %k.010, 1
  %cmp6 = icmp samesign ult i32 %k.010, 99
  br i1 %cmp6, label %for.body8, label %for.inc19, !llvm.loop !19

for.inc19:                                        ; preds = %for.body8
  store double %add, ptr %arrayidx18, align 8
  %inc20 = add nuw nsw i32 %j.011, 1
  %cmp2 = icmp samesign ult i32 %j.011, 99
  br i1 %cmp2, label %for.cond5.preheader, label %for.inc22, !llvm.loop !20

for.inc22:                                        ; preds = %for.inc19
  %inc23 = add nuw nsw i32 %i.012, 1
  %cmp = icmp samesign ult i32 %i.012, 99
  br i1 %cmp, label %for.cond1.preheader, label %for.end24, !llvm.loop !21

for.end24:                                        ; preds = %for.inc22
  ret void
}

!4 = !{!5, !6, i64 0}
!5 = !{!"__libc_errno", !6, i64 0}
!6 = !{!"int", !7, i64 0}
!7 = !{!"omnipotent char", !8, i64 0}
!8 = !{!"Simple C/C++ TBAA"}
!9 = !{!10, !10, i64 0}
!10 = !{!"double", !7, i64 0}
!11 = distinct !{!11, !12}
!12 = !{!"llvm.loop.mustprogress"}
!13 = distinct !{!13, !12}
!14 = distinct !{!14, !12, !15}
!15 = !{!"llvm.loop.interchange.enable"}
!16 = distinct !{!16, !12}
!17 = distinct !{!17, !12}
!18 = distinct !{!18, !12}
!19 = distinct !{!19, !12}
!20 = distinct !{!20, !12}
!21 = distinct !{!21, !12, !22}
!22 = !{!"llvm.loop.interchange.disable"}

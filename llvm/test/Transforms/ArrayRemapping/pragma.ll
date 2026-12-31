; "#pragma loopopt remap" and "noremap" in Clang mark the allocations of an
; array. An array with an allocation that has "noremap" is left as it is,
; and where some allocation of the program has "remap", only the arrays
; that have it are remapped.
;
; Two arrays of 1000 records of 20 doubles, each with loops of its own; the
; first has "remap", the second "noremap".
;
; RUN: opt -passes='array-remapping,verify' -S %s | FileCheck %s --check-prefix=ONE
; Without the marks both are remapped.
; RUN: sed 's/, !loopopt.[a-z]* ![0-9]*//' %s \
; RUN:   | opt -passes='array-remapping,verify' -S | FileCheck %s --check-prefix=BOTH
; With "noremap" on both, neither is.
; RUN: sed 's/!loopopt.remap/!loopopt.noremap/' %s \
; RUN:   | opt -passes='array-remapping,verify' -S | FileCheck %s --check-prefix=NONE

; The first array: the elements of the records are 8000 bytes apart.
; ONE: add i64 %{{.*}}, 8000
; The second: a record is 160 bytes.
; ONE: mul nuw nsw i64 %{{.*}}, 160

; BOTH: add i64 %{{.*}}, 8000
; BOTH-NOT: mul nuw nsw i64 %{{.*}}, 160

; NONE-NOT: add i64 %{{.*}}, 8000

@a = internal unnamed_addr global ptr null, align 8, !guid !0
@b = internal unnamed_addr global ptr null, align 8, !guid !1

define double @run() !guid !13 {
entry:
  %call = tail call noalias dereferenceable_or_null(160000) ptr @malloc(i64 160000), !loopopt.remap !14
  store ptr %call, ptr @a, align 8
  %call1 = tail call noalias dereferenceable_or_null(160000) ptr @malloc(i64 160000), !loopopt.noremap !14
  store ptr %call1, ptr @b, align 8
  %tobool = icmp ne ptr %call, null
  %tobool2 = icmp ne ptr %call1, null
  %or.cond = and i1 %tobool, %tobool2
  br i1 %or.cond, label %for.cond1.preheader.i, label %return

for.cond1.preheader.i:                            ; preds = %for.cond1.preheader.i, %entry
  %c.018.i = phi i64 [ %add.1.i, %for.cond1.preheader.i ], [ 0, %entry ]
  %.idx.i = mul nuw nsw i64 %c.018.i, 160
  %0 = getelementptr inbounds nuw i8, ptr %call, i64 %.idx.i
  %conv5.i = uitofp nneg i64 %c.018.i to double
  store double %conv5.i, ptr %0, align 8
  %add.1.i = add nuw nsw i64 %c.018.i, 1
  %conv5.1.i = uitofp nneg i64 %add.1.i to double
  %arrayidx.1.i = getelementptr inbounds nuw i8, ptr %0, i64 8
  store double %conv5.1.i, ptr %arrayidx.1.i, align 8
  %add.2.i = add nuw nsw i64 %c.018.i, 2
  %conv5.2.i = uitofp nneg i64 %add.2.i to double
  %arrayidx.2.i = getelementptr inbounds nuw i8, ptr %0, i64 16
  store double %conv5.2.i, ptr %arrayidx.2.i, align 8
  %add.3.i = add nuw nsw i64 %c.018.i, 3
  %conv5.3.i = uitofp nneg i64 %add.3.i to double
  %arrayidx.3.i = getelementptr inbounds nuw i8, ptr %0, i64 24
  store double %conv5.3.i, ptr %arrayidx.3.i, align 8
  %add.4.i = add nuw nsw i64 %c.018.i, 4
  %conv5.4.i = uitofp nneg i64 %add.4.i to double
  %arrayidx.4.i = getelementptr inbounds nuw i8, ptr %0, i64 32
  store double %conv5.4.i, ptr %arrayidx.4.i, align 8
  %add.5.i = add nuw nsw i64 %c.018.i, 5
  %conv5.5.i = uitofp nneg i64 %add.5.i to double
  %arrayidx.5.i = getelementptr inbounds nuw i8, ptr %0, i64 40
  store double %conv5.5.i, ptr %arrayidx.5.i, align 8
  %add.6.i = add nuw nsw i64 %c.018.i, 6
  %conv5.6.i = uitofp nneg i64 %add.6.i to double
  %arrayidx.6.i = getelementptr inbounds nuw i8, ptr %0, i64 48
  store double %conv5.6.i, ptr %arrayidx.6.i, align 8
  %add.7.i = add nuw nsw i64 %c.018.i, 7
  %conv5.7.i = uitofp nneg i64 %add.7.i to double
  %arrayidx.7.i = getelementptr inbounds nuw i8, ptr %0, i64 56
  store double %conv5.7.i, ptr %arrayidx.7.i, align 8
  %add.8.i = add nuw nsw i64 %c.018.i, 8
  %conv5.8.i = uitofp nneg i64 %add.8.i to double
  %arrayidx.8.i = getelementptr inbounds nuw i8, ptr %0, i64 64
  store double %conv5.8.i, ptr %arrayidx.8.i, align 8
  %add.9.i = add nuw nsw i64 %c.018.i, 9
  %conv5.9.i = uitofp nneg i64 %add.9.i to double
  %arrayidx.9.i = getelementptr inbounds nuw i8, ptr %0, i64 72
  store double %conv5.9.i, ptr %arrayidx.9.i, align 8
  %add.10.i = add nuw nsw i64 %c.018.i, 10
  %conv5.10.i = uitofp nneg i64 %add.10.i to double
  %arrayidx.10.i = getelementptr inbounds nuw i8, ptr %0, i64 80
  store double %conv5.10.i, ptr %arrayidx.10.i, align 8
  %add.11.i = add nuw nsw i64 %c.018.i, 11
  %conv5.11.i = uitofp nneg i64 %add.11.i to double
  %arrayidx.11.i = getelementptr inbounds nuw i8, ptr %0, i64 88
  store double %conv5.11.i, ptr %arrayidx.11.i, align 8
  %add.12.i = add nuw nsw i64 %c.018.i, 12
  %conv5.12.i = uitofp nneg i64 %add.12.i to double
  %arrayidx.12.i = getelementptr inbounds nuw i8, ptr %0, i64 96
  store double %conv5.12.i, ptr %arrayidx.12.i, align 8
  %add.13.i = add nuw nsw i64 %c.018.i, 13
  %conv5.13.i = uitofp nneg i64 %add.13.i to double
  %arrayidx.13.i = getelementptr inbounds nuw i8, ptr %0, i64 104
  store double %conv5.13.i, ptr %arrayidx.13.i, align 8
  %add.14.i = add nuw nsw i64 %c.018.i, 14
  %conv5.14.i = uitofp nneg i64 %add.14.i to double
  %arrayidx.14.i = getelementptr inbounds nuw i8, ptr %0, i64 112
  store double %conv5.14.i, ptr %arrayidx.14.i, align 8
  %add.15.i = add nuw nsw i64 %c.018.i, 15
  %conv5.15.i = uitofp nneg i64 %add.15.i to double
  %arrayidx.15.i = getelementptr inbounds nuw i8, ptr %0, i64 120
  store double %conv5.15.i, ptr %arrayidx.15.i, align 8
  %add.16.i = add nuw nsw i64 %c.018.i, 16
  %conv5.16.i = uitofp nneg i64 %add.16.i to double
  %arrayidx.16.i = getelementptr inbounds nuw i8, ptr %0, i64 128
  store double %conv5.16.i, ptr %arrayidx.16.i, align 8
  %add.17.i = add nuw nsw i64 %c.018.i, 17
  %conv5.17.i = uitofp nneg i64 %add.17.i to double
  %arrayidx.17.i = getelementptr inbounds nuw i8, ptr %0, i64 136
  store double %conv5.17.i, ptr %arrayidx.17.i, align 8
  %add.18.i = add nuw nsw i64 %c.018.i, 18
  %conv5.18.i = uitofp nneg i64 %add.18.i to double
  %arrayidx.18.i = getelementptr inbounds nuw i8, ptr %0, i64 144
  store double %conv5.18.i, ptr %arrayidx.18.i, align 8
  %add.19.i = add nuw nsw i64 %c.018.i, 19
  %conv5.19.i = uitofp nneg i64 %add.19.i to double
  %arrayidx.19.i = getelementptr inbounds nuw i8, ptr %0, i64 152
  store double %conv5.19.i, ptr %arrayidx.19.i, align 8
  %exitcond.not.i = icmp eq i64 %add.1.i, 1000
  br i1 %exitcond.not.i, label %for.cond1.preheader.i5, label %for.cond1.preheader.i, !llvm.loop !20

for.cond1.preheader.i5:                           ; preds = %for.cond1.preheader.i5, %for.cond1.preheader.i
  %c.018.i6 = phi i64 [ %add.1.i9, %for.cond1.preheader.i5 ], [ 0, %for.cond1.preheader.i ]
  %.idx.i7 = mul nuw nsw i64 %c.018.i6, 160
  %1 = getelementptr inbounds nuw i8, ptr %call1, i64 %.idx.i7
  %conv5.i8 = uitofp nneg i64 %c.018.i6 to double
  store double %conv5.i8, ptr %1, align 8
  %add.1.i9 = add nuw nsw i64 %c.018.i6, 1
  %conv5.1.i10 = uitofp nneg i64 %add.1.i9 to double
  %arrayidx.1.i11 = getelementptr inbounds nuw i8, ptr %1, i64 8
  store double %conv5.1.i10, ptr %arrayidx.1.i11, align 8
  %add.2.i12 = add nuw nsw i64 %c.018.i6, 2
  %conv5.2.i13 = uitofp nneg i64 %add.2.i12 to double
  %arrayidx.2.i14 = getelementptr inbounds nuw i8, ptr %1, i64 16
  store double %conv5.2.i13, ptr %arrayidx.2.i14, align 8
  %add.3.i15 = add nuw nsw i64 %c.018.i6, 3
  %conv5.3.i16 = uitofp nneg i64 %add.3.i15 to double
  %arrayidx.3.i17 = getelementptr inbounds nuw i8, ptr %1, i64 24
  store double %conv5.3.i16, ptr %arrayidx.3.i17, align 8
  %add.4.i18 = add nuw nsw i64 %c.018.i6, 4
  %conv5.4.i19 = uitofp nneg i64 %add.4.i18 to double
  %arrayidx.4.i20 = getelementptr inbounds nuw i8, ptr %1, i64 32
  store double %conv5.4.i19, ptr %arrayidx.4.i20, align 8
  %add.5.i21 = add nuw nsw i64 %c.018.i6, 5
  %conv5.5.i22 = uitofp nneg i64 %add.5.i21 to double
  %arrayidx.5.i23 = getelementptr inbounds nuw i8, ptr %1, i64 40
  store double %conv5.5.i22, ptr %arrayidx.5.i23, align 8
  %add.6.i24 = add nuw nsw i64 %c.018.i6, 6
  %conv5.6.i25 = uitofp nneg i64 %add.6.i24 to double
  %arrayidx.6.i26 = getelementptr inbounds nuw i8, ptr %1, i64 48
  store double %conv5.6.i25, ptr %arrayidx.6.i26, align 8
  %add.7.i27 = add nuw nsw i64 %c.018.i6, 7
  %conv5.7.i28 = uitofp nneg i64 %add.7.i27 to double
  %arrayidx.7.i29 = getelementptr inbounds nuw i8, ptr %1, i64 56
  store double %conv5.7.i28, ptr %arrayidx.7.i29, align 8
  %add.8.i30 = add nuw nsw i64 %c.018.i6, 8
  %conv5.8.i31 = uitofp nneg i64 %add.8.i30 to double
  %arrayidx.8.i32 = getelementptr inbounds nuw i8, ptr %1, i64 64
  store double %conv5.8.i31, ptr %arrayidx.8.i32, align 8
  %add.9.i33 = add nuw nsw i64 %c.018.i6, 9
  %conv5.9.i34 = uitofp nneg i64 %add.9.i33 to double
  %arrayidx.9.i35 = getelementptr inbounds nuw i8, ptr %1, i64 72
  store double %conv5.9.i34, ptr %arrayidx.9.i35, align 8
  %add.10.i36 = add nuw nsw i64 %c.018.i6, 10
  %conv5.10.i37 = uitofp nneg i64 %add.10.i36 to double
  %arrayidx.10.i38 = getelementptr inbounds nuw i8, ptr %1, i64 80
  store double %conv5.10.i37, ptr %arrayidx.10.i38, align 8
  %add.11.i39 = add nuw nsw i64 %c.018.i6, 11
  %conv5.11.i40 = uitofp nneg i64 %add.11.i39 to double
  %arrayidx.11.i41 = getelementptr inbounds nuw i8, ptr %1, i64 88
  store double %conv5.11.i40, ptr %arrayidx.11.i41, align 8
  %add.12.i42 = add nuw nsw i64 %c.018.i6, 12
  %conv5.12.i43 = uitofp nneg i64 %add.12.i42 to double
  %arrayidx.12.i44 = getelementptr inbounds nuw i8, ptr %1, i64 96
  store double %conv5.12.i43, ptr %arrayidx.12.i44, align 8
  %add.13.i45 = add nuw nsw i64 %c.018.i6, 13
  %conv5.13.i46 = uitofp nneg i64 %add.13.i45 to double
  %arrayidx.13.i47 = getelementptr inbounds nuw i8, ptr %1, i64 104
  store double %conv5.13.i46, ptr %arrayidx.13.i47, align 8
  %add.14.i48 = add nuw nsw i64 %c.018.i6, 14
  %conv5.14.i49 = uitofp nneg i64 %add.14.i48 to double
  %arrayidx.14.i50 = getelementptr inbounds nuw i8, ptr %1, i64 112
  store double %conv5.14.i49, ptr %arrayidx.14.i50, align 8
  %add.15.i51 = add nuw nsw i64 %c.018.i6, 15
  %conv5.15.i52 = uitofp nneg i64 %add.15.i51 to double
  %arrayidx.15.i53 = getelementptr inbounds nuw i8, ptr %1, i64 120
  store double %conv5.15.i52, ptr %arrayidx.15.i53, align 8
  %add.16.i54 = add nuw nsw i64 %c.018.i6, 16
  %conv5.16.i55 = uitofp nneg i64 %add.16.i54 to double
  %arrayidx.16.i56 = getelementptr inbounds nuw i8, ptr %1, i64 128
  store double %conv5.16.i55, ptr %arrayidx.16.i56, align 8
  %add.17.i57 = add nuw nsw i64 %c.018.i6, 17
  %conv5.17.i58 = uitofp nneg i64 %add.17.i57 to double
  %arrayidx.17.i59 = getelementptr inbounds nuw i8, ptr %1, i64 136
  store double %conv5.17.i58, ptr %arrayidx.17.i59, align 8
  %add.18.i60 = add nuw nsw i64 %c.018.i6, 18
  %conv5.18.i61 = uitofp nneg i64 %add.18.i60 to double
  %arrayidx.18.i62 = getelementptr inbounds nuw i8, ptr %1, i64 144
  store double %conv5.18.i61, ptr %arrayidx.18.i62, align 8
  %add.19.i63 = add nuw nsw i64 %c.018.i6, 19
  %conv5.19.i64 = uitofp nneg i64 %add.19.i63 to double
  %arrayidx.19.i65 = getelementptr inbounds nuw i8, ptr %1, i64 152
  store double %conv5.19.i64, ptr %arrayidx.19.i65, align 8
  %exitcond.not.i66 = icmp eq i64 %add.1.i9, 1000
  br i1 %exitcond.not.i66, label %for.body.i, label %for.cond1.preheader.i5, !llvm.loop !22

for.body.i:                                       ; preds = %for.body.i, %for.cond1.preheader.i5
  %c.015.i = phi i64 [ %inc.i.1, %for.body.i ], [ 0, %for.cond1.preheader.i5 ]
  %s.014.i = phi double [ %add8.i.1, %for.body.i ], [ 0.000000e+00, %for.cond1.preheader.i5 ]
  %.idx.i67 = mul nuw nsw i64 %c.015.i, 160
  %2 = getelementptr inbounds nuw i8, ptr %call, i64 %.idx.i67
  %arrayidx.i = getelementptr inbounds nuw i8, ptr %2, i64 24
  %3 = load double, ptr %arrayidx.i, align 8
  %arrayidx3.i = getelementptr inbounds nuw i8, ptr %2, i64 56
  %4 = load double, ptr %arrayidx3.i, align 8
  %arrayidx7.i = getelementptr inbounds nuw i8, ptr %2, i64 88
  %5 = load double, ptr %arrayidx7.i, align 8
  %6 = tail call double @llvm.fmuladd.f64(double %3, double %4, double %5)
  %add8.i = fadd double %s.014.i, %6
  %7 = mul nuw i64 %c.015.i, 160
  %8 = getelementptr inbounds nuw i8, ptr %call, i64 %7
  %arrayidx.i.1 = getelementptr inbounds nuw i8, ptr %8, i64 184
  %9 = load double, ptr %arrayidx.i.1, align 8
  %arrayidx3.i.1 = getelementptr inbounds nuw i8, ptr %8, i64 216
  %10 = load double, ptr %arrayidx3.i.1, align 8
  %arrayidx7.i.1 = getelementptr inbounds nuw i8, ptr %8, i64 248
  %11 = load double, ptr %arrayidx7.i.1, align 8
  %12 = tail call double @llvm.fmuladd.f64(double %9, double %10, double %11)
  %add8.i.1 = fadd double %add8.i, %12
  %inc.i.1 = add nuw nsw i64 %c.015.i, 2
  %exitcond.not.i68.1 = icmp eq i64 %inc.i.1, 1000
  br i1 %exitcond.not.i68.1, label %for.body.i69, label %for.body.i, !llvm.loop !23

for.body.i69:                                     ; preds = %for.body.i69, %for.body.i
  %c.015.i70 = phi i64 [ %inc.i77.1, %for.body.i69 ], [ 0, %for.body.i ]
  %s.014.i71 = phi double [ %add8.i76.1, %for.body.i69 ], [ 0.000000e+00, %for.body.i ]
  %.idx.i72 = mul nuw nsw i64 %c.015.i70, 160
  %13 = getelementptr inbounds nuw i8, ptr %call1, i64 %.idx.i72
  %arrayidx.i73 = getelementptr inbounds nuw i8, ptr %13, i64 24
  %14 = load double, ptr %arrayidx.i73, align 8
  %arrayidx3.i74 = getelementptr inbounds nuw i8, ptr %13, i64 56
  %15 = load double, ptr %arrayidx3.i74, align 8
  %arrayidx7.i75 = getelementptr inbounds nuw i8, ptr %13, i64 88
  %16 = load double, ptr %arrayidx7.i75, align 8
  %17 = tail call double @llvm.fmuladd.f64(double %14, double %15, double %16)
  %add8.i76 = fadd double %s.014.i71, %17
  %18 = mul nuw i64 %c.015.i70, 160
  %19 = getelementptr inbounds nuw i8, ptr %call1, i64 %18
  %arrayidx.i73.1 = getelementptr inbounds nuw i8, ptr %19, i64 184
  %20 = load double, ptr %arrayidx.i73.1, align 8
  %arrayidx3.i74.1 = getelementptr inbounds nuw i8, ptr %19, i64 216
  %21 = load double, ptr %arrayidx3.i74.1, align 8
  %arrayidx7.i75.1 = getelementptr inbounds nuw i8, ptr %19, i64 248
  %22 = load double, ptr %arrayidx7.i75.1, align 8
  %23 = tail call double @llvm.fmuladd.f64(double %20, double %21, double %22)
  %add8.i76.1 = fadd double %add8.i76, %23
  %inc.i77.1 = add nuw nsw i64 %c.015.i70, 2
  %exitcond.not.i78.1 = icmp eq i64 %inc.i77.1, 1000
  br i1 %exitcond.not.i78.1, label %sum_b.exit, label %for.body.i69, !llvm.loop !24

sum_b.exit:                                       ; preds = %for.body.i69
  %add = fadd double %add8.i.1, %add8.i76.1
  tail call void @free(ptr nonnull %call)
  tail call void @free(ptr nonnull %call1)
  br label %return

return:                                           ; preds = %sum_b.exit, %entry
  %retval.0 = phi double [ %add, %sum_b.exit ], [ 1.000000e+00, %entry ]
  ret double %retval.0
}

declare noalias ptr @malloc(i64 noundef)

declare void @free(ptr allocptr captures(none))

declare double @llvm.fmuladd.f64(double, double, double)

!0 = !{i64 1971552576188396035}
!1 = !{i64 -6109686218910886251}
!8 = !{!9, !10, i64 0}
!9 = !{!"__libc_errno", !10, i64 0}
!10 = !{!"int", !11, i64 0}
!11 = !{!"omnipotent char", !12, i64 0}
!12 = !{!"Simple C/C++ TBAA"}
!13 = !{i64 -5947782496765070939}
!14 = !{}
!15 = !{!16, !16, i64 0}
!16 = !{!"p1 double", !17, i64 0}
!17 = !{!"any pointer", !11, i64 0}
!18 = !{!19, !19, i64 0}
!19 = !{!"double", !11, i64 0}
!20 = distinct !{!20, !21}
!21 = !{!"llvm.loop.mustprogress"}
!22 = distinct !{!22, !21}
!23 = distinct !{!23, !21}
!24 = distinct !{!24, !21}

options obs=100; /* cap input rows for the captured run */
/* write three small fixed-width records (columns follow the layout in the INPUT statement) so the script can read exam.dat */
filename mk "exam.dat";
data _null_;
  file mk lrecl=6235;
  do i = 1 to 3;
    put @1 i z5. @6 i z5. @11 '1' @15 '2' @16 (20 + i * 10) z2. @6233 '0';
  end;
run;

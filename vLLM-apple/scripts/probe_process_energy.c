#include <libproc.h>
#include <sys/resource.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv) {
 struct rusage_info_v6 r={0};
 if(argc!=2 || proc_pid_rusage(atoi(argv[1]),RUSAGE_INFO_V6,(rusage_info_t *)&r)) return 1;
 printf("%llu\n",r.ri_energy_nj);
}

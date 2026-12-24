#include "advent.h"
int asking;
char *readline(const char *prompt) {
    (void)prompt;
    printf("\n@STATE [%d,%d,%d,%d,%d,%d,%d,[",game.loc,game.turns,score(quitgame),asking,!!DARK(game.loc),game.prop[LAMP],game.limit);
    for(int i=1;i<=NOBJECTS;i++) printf("%s[%d,%d,%d]",i>1?",":"",game.place[i],game.fixed[i],game.prop[i]);
    printf("],[");
    for(int i=1;i<=NDWARVES;i++) printf("%s%d",i>1?",":"",game.dseen[i] ? game.dloc[i] : 0);
    puts("]]");fflush(stdout);
    char *s=NULL; size_t n=0;
    if(getline(&s,&n,stdin)<0){free(s);return NULL;}
    return s;
}

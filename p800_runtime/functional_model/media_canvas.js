// Canvas geometry runs as native JS. The optional media peripheral composites
// horizontal spans into the indexed back buffer under the existing scissor.
function _ku_canvas(c) {
    if(c._kuState===undefined){
        c._kuState={m:[1,0,0,1,0,0],stack:null,path:null,last:null,sub:null,opacity:1,composite:"source-over"};
    }
    return c._kuState;
}
function _ku_matrix(c,a,b,d,e,x,y) {
    if(a===undefined){a=1;b=0;d=0;e=1;x=0;y=0;}
    else if(typeof a==="object" && a){
        var matrix=a;a=matrix.a===undefined?1:matrix.a;b=matrix.b || 0;
        d=matrix.c || 0;e=matrix.d===undefined?1:matrix.d;x=matrix.e || 0;y=matrix.f || 0;
    }
    if(!isFinite(a)||!isFinite(b)||!isFinite(d)||!isFinite(e)||!isFinite(x)||!isFinite(y))return;
    _ku_canvas(c).m=[a,b,d,e,x,y];
}
function _ku_transform(c,a,b,d,e,x,y) {
    var m=_ku_canvas(c).m;
    _ku_matrix(c,m[0]*a+m[2]*b,m[1]*a+m[3]*b,m[0]*d+m[2]*e,m[1]*d+m[3]*e,
        m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]);
}
function _ku_scale(c,x,y){_ku_transform(c,x,0,0,y,0,0);}
function _ku_rotate(c,t){var a=Math.cos(t),b=Math.sin(t);_ku_transform(c,a,b,-b,a,0,0);}
function _ku_translate(c,x,y){_ku_transform(c,1,0,0,1,x,y);}
function _ku_resetMatrix(c){_ku_matrix(c,1,0,0,1,0,0);}
// The native font setter updates the hardware glyph scaler, but the FPGA
// does not store that string in the Canvas object. Keep it for reads and saves.
function _ku_font(c,value){
    _ku_canvas(c).fontSpec=value;c.font=value;return value;
}
function _ku_save(c){
    var s=_ku_canvas(c);
    s.stack={next:s.stack,m:s.m,opacity:s.opacity,composite:s.composite,fill:c.fillStyle,stroke:c.strokeStyle,
        width:c.lineWidth,fontSpec:s.fontSpec,align:c.textAlign,baseline:c.textBaseline};
}
function _ku_restore(c){
    var s=_ku_canvas(c),p=s.stack;
    if(!p)return;
    s.stack=p.next;s.m=p.m;s.opacity=p.opacity;
    if(s.composite!==p.composite)_ku_composite(c,p.composite);
    c.fillStyle=p.fill;c.strokeStyle=p.stroke;c.lineWidth=p.width;
    s.fontSpec=p.fontSpec;c.font=p.fontSpec===undefined?"8px monospace":p.fontSpec;c.textAlign=p.align;c.textBaseline=p.baseline;
}
function _ku_composite(c,value){
    var mode=value==="source-over"?0:value==="lighter"?1:value==="destination-out"?2:-1;
    if(mode>=0){
        if(toolbox(20,9,mode,0)!==1)runtimeFault(5);
        _ku_canvas(c).composite=value;
    }
    return value;
}
function _ku_alpha(c,value){
    if(value>=0 && value<=1)_ku_canvas(c).opacity=Number(value);
    return value;
}
function _ku_coord(c,x,y) {
    var m=_ku_canvas(c).m,view=_ku_view();
    return [(m[0]*x+m[2]*y+m[4])*view[0]+view[2],(m[1]*x+m[3]*y+m[5])*view[1]+view[3]];
}
function _ku_begin(c){var s=_ku_canvas(c);s.path=null;s.last=null;s.sub=null;s.oval=null;}
function _ku_expandOval(s){
    var o=s.oval;
    if(!o)return;
    s.oval=null;
    var n=o[6],cs=Math.cos(o[5]/n),sn=Math.sin(o[5]/n),a=Math.cos(o[4]),b=Math.sin(o[4]);
    for(var i=0;i<=n;i++){
        _ku_append(s,[o[0]+o[2]*a,o[1]+o[3]*b],false);
        var next=a*cs-b*sn;b=a*sn+b*cs;a=next;
    }
}
function _ku_pushPoint(s,p,move){
    if(s.oval)_ku_expandOval(s);
    _ku_append(s,p,move);
}
function _ku_append(s,p,move){
    if(move || !s.sub){
        var part={head:null,tail:null,next:null};
        if(s.last)s.last.next=part;else s.path=part;
        s.last=part;s.sub=part;
    }
    var point={x:p[0],y:p[1],next:null};
    if(s.sub.tail)s.sub.tail.next=point;else s.sub.head=point;
    s.sub.tail=point;
}
function _ku_move(c,x,y){_ku_pushPoint(_ku_canvas(c),_ku_coord(c,x,y),true);}
function _ku_line(c,x,y){_ku_pushPoint(_ku_canvas(c),_ku_coord(c,x,y),false);}
function _ku_close(c){
    var s=_ku_canvas(c);
    if(s.oval)_ku_expandOval(s);
    var part=s.sub;
    if(part && part.head!==part.tail)_ku_pushPoint(s,[part.head.x,part.head.y],false);
}
function _ku_pathRect(c,x,y,w,h){
    // A closed axis-aligned box needs only two corners. The current
    // point stays at the start so a following line or curve works as usual.
    var s=_ku_canvas(c);
    if(!s.m[1] && !s.m[2]){
        _ku_move(c,x,y);
        s.sub.box=_ku_coord(c,x+w,y+h);
        return;
    }
    _ku_move(c,x,y);_ku_line(c,x+w,y);_ku_line(c,x+w,y+h);_ku_line(c,x,y+h);_ku_close(c);
}
function _ku_ellipse(c,x,y,rx,ry,rotation,start,end,ccw){
    if(rx<0||ry<0){runtimeFault(4);return;}
    if(!isFinite(x+y+rx+ry+rotation+start+end))return;
    var turn=2*Math.PI,span=end-start;
    if(ccw){span=span<=-turn?-turn:span%turn;if(span>0)span-=turn;}
    else{span=span>=turn?turn:span%turn;if(span<0)span+=turn;}
    var m=_ku_canvas(c).m,extent=Math.max(rx,ry)*Math.max(Math.abs(m[0])+Math.abs(m[2]),Math.abs(m[1])+Math.abs(m[3]));
    var n=Math.max(1,Math.min(512,Math.ceil(Math.abs(span)*Math.sqrt(Math.max(1,extent)))));
    // Keep a complete ellipse in device space. Only a stroke or compound
    // path needs to allocate individual vertices.
    var s=_ku_canvas(c);
    if(!s.path && !s.oval && !rotation && !m[1] && !m[2] && Math.abs(span)===turn){
        var v=_ku_view(),center=_ku_coord(c,x,y);
        s.oval=[center[0],center[1],rx*m[0]*v[0],ry*m[3]*v[1],start,span,n];
        return;
    }
    var cr=Math.cos(rotation),sr=Math.sin(rotation),cs=Math.cos(span/n),sn=Math.sin(span/n);
    var a=Math.cos(start),b=Math.sin(start),i,next;
    for(i=0;i<=n;i++){
        _ku_line(c,x+rx*a*cr-ry*b*sr,y+rx*a*sr+ry*b*cr);
        next=a*cs-b*sn;b=a*sn+b*cs;a=next;
    }
}
function _ku_arc(c,x,y,r,start,end,ccw){_ku_ellipse(c,x,y,r,r,0,start,end,ccw);}
function _ku_currentUserPoint(s){
    var m=s.m, v=_ku_view(), p=s.sub.tail;
    var det=m[0]*m[3]-m[1]*m[2];
    if(!det || !v[0] || !v[1])return null;
    var x=(p.x-v[2])/v[0]-m[4], y=(p.y-v[3])/v[1]-m[5];
    return [(m[3]*x-m[2]*y)/det,(m[0]*y-m[1]*x)/det];
}
function _ku_arcTo(c,x,y,ex,ey,r){
    x=Number(x);y=Number(y);ex=Number(ex);ey=Number(ey);r=Number(r);
    if(r<0){runtimeFault(4);return;}
    if(!isFinite(x)||!isFinite(y)||!isFinite(ex)||!isFinite(ey)||!isFinite(r))return;
    var s=_ku_canvas(c);
    if(s.oval)_ku_expandOval(s);
    if(!s.sub){_ku_move(c,x,y);return;}
    var p=_ku_currentUserPoint(s);
    if(!p || !r){_ku_line(c,x,y);return;}
    var ux=p[0]-x, uy=p[1]-y, vx=ex-x, vy=ey-y;
    var ul=Math.sqrt(ux*ux+uy*uy), vl=Math.sqrt(vx*vx+vy*vy);
    if(!ul || !vl){_ku_line(c,x,y);return;}
    ux/=ul;uy/=ul;vx/=vl;vy/=vl;
    var cross=ux*vy-uy*vx;
    if(!cross){_ku_line(c,x,y);return;}
    // The circle touches both legs at the same distance from the corner.
    var tangent=r*(1+ux*vx+uy*vy)/Math.abs(cross);
    var offset=cross>0?r:-r;
    var cx=x+ux*tangent-uy*offset, cy=y+uy*tangent+ux*offset;
    _ku_arc(c,cx,cy,r,Math.atan2(y+uy*tangent-cy,x+ux*tangent-cx),
        Math.atan2(y+vy*tangent-cy,x+vx*tangent-cx),cross>0);
}
function _ku_curve(c,p,q,r,cubic){
    var s=_ku_canvas(c);
    if(s.oval)_ku_expandOval(s);
    if(!s.sub)_ku_pushPoint(s,p,true);
    var a=s.sub.tail,n=Math.max(4,Math.min(96,Math.ceil(Math.sqrt(Math.abs(r[0]-a.x)+Math.abs(r[1]-a.y)+Math.abs(p[0]-q[0])+Math.abs(p[1]-q[1]))*2)));
    for(var i=1;i<=n;i++){
        var t=i/n,u=1-t,px,py;
        if(cubic){px=u*u*u*a.x+3*u*u*t*p[0]+3*u*t*t*q[0]+t*t*t*r[0];py=u*u*u*a.y+3*u*u*t*p[1]+3*u*t*t*q[1]+t*t*t*r[1];}
        else{px=u*u*a.x+2*u*t*p[0]+t*t*r[0];py=u*u*a.y+2*u*t*p[1]+t*t*r[1];}
        _ku_pushPoint(s,[px,py],false);
    }
}
function _ku_quad(c,x,y,ex,ey){var p=_ku_coord(c,x,y);_ku_curve(c,p,p,_ku_coord(c,ex,ey),false);}
function _ku_bezier(c,x,y,qx,qy,ex,ey){_ku_curve(c,_ku_coord(c,x,y),_ku_coord(c,qx,qy),_ku_coord(c,ex,ey),true);}
function _ku_hex(s,i){var b=strByte(s,i);return b>=48&&b<=57?b-48:(b|32)-87;}
function _ku_rgbByte(v){return Math.max(0,Math.min(255,Math.round(v)));}
function _ku_rgb(r,g,b){
    return {rgba:4278190080+_ku_rgbByte(r)*65536+_ku_rgbByte(g)*256+_ku_rgbByte(b)};
}
function _ku_hslChannel(h, s, l, offset){
    var k=(offset+h/30)%12;
    return _ku_rgbByte(255*(l-s*Math.min(l,1-l)*Math.max(-1,Math.min(k-3,Math.min(9-k,1)))));
}
function _ku_hsl(h,s,l,a){
    h=((h%360)+360)%360;
    s=Math.max(0,Math.min(1,s/100));
    l=Math.max(0,Math.min(1,l/100));
    return {rgba:_ku_rgbByte(a*255)*16777216+_ku_hslChannel(h,s,l,0)*65536+
        _ku_hslChannel(h,s,l,8)*256+_ku_hslChannel(h,s,l,4)};
}
// Strings kept in palettes and gradient stops reach the painter at runtime.
function _ku_hslString(s){
    var parts=s.slice(s.indexOf("(")+1,-1).split(",");
    if(parts.length!==3 && parts.length!==4)return 4278190080;
    var alpha=parts.length===4?parseFloat(parts[3]):1;
    if(parts.length===4 && parts[3].indexOf("%")>=0)alpha/=100;
    return _ku_hsl(parseFloat(parts[0]),parseFloat(parts[1]),parseFloat(parts[2]),alpha).rgba;
}
function _ku_solidColor(style){
    return style && typeof style==="object" && style.rgba!==undefined ? style.rgba : _ku_rgba(style);
}
function _ku_rgba(value){
    if(typeof value==="number")return (toolbox(22,value&255,0,0)&16777215)+4278190080;
    if(typeof value!=="string")return 4278190080;
    if(strByte(value,0)===35){
        var n=value.length,r,g,b,a=255;
        if(n===4||n===5){r=17*_ku_hex(value,1);g=17*_ku_hex(value,2);b=17*_ku_hex(value,3);if(n===5)a=17*_ku_hex(value,4);}
        else if(n===7||n===9){r=16*_ku_hex(value,1)+_ku_hex(value,2);g=16*_ku_hex(value,3)+_ku_hex(value,4);b=16*_ku_hex(value,5)+_ku_hex(value,6);if(n===9)a=16*_ku_hex(value,7)+_ku_hex(value,8);}
        else return 4278190080;
        return a*16777216+r*65536+g*256+b;
    }
    if(value==="transparent")return 0;
    if(value.slice(0,3)==="rgb"){
        var start=value.indexOf("("),parts=value.slice(start+1,-1).split(",");
        if(parts.length>=3){
            var alpha=parts.length>3?Math.max(0,Math.min(1,Number(parts[3]))):1;
            return Math.round(alpha*255)*16777216+_ku_channel(parts[0])*65536+_ku_channel(parts[1])*256+_ku_channel(parts[2]);
        }
    }
    return _ku_namedColor(value);
}
function _ku_channel(v){return Math.max(0,Math.min(255,Math.round(parseFloat(v)*(v.indexOf("%")<0?1:2.55))));}
function _ku_gradient(c,x0,y0,x1,y1){
    var a=_ku_coord(c,x0,y0),b=_ku_coord(c,x1,y1),dx=b[0]-a[0],dy=b[1]-a[1],den=dx*dx+dy*dy;
    var g={gradient:1,x:a[0],y:a[1],dx:den?dx/den:0,dy:den?dy/den:0,valid:den>0,stops:null,rev:0};
    g.addColorStop=function(pos,color){
        if(!(pos>=0&&pos<=1)){runtimeFault(4);return;}
        var stop={t:Number(pos),rgba:_ku_rgba(color),next:null},before=null,cur=g.stops;
        while(cur && cur.t<=pos){before=cur;cur=cur.next;}
        stop.next=cur;if(before)before.next=stop;else g.stops=stop;g.rev++;
    };
    return g;
}
// Map device pixels back to the coordinate system of the two circles.
function _ku_radial(c,x0,y0,r0,x1,y1,r1){
    if(r0<0 || r1<0){runtimeFault(4);return;}
    var g=_ku_gradient(c,x0,y0,x1,y1),m=_ku_canvas(c).m,view=_ku_view();
    var det=m[0]*m[3]-m[1]*m[2];
    g.radial=true;g.valid=det!==0 && (r0!==r1 || x0!==x1 || y0!==y1);
    g.dx=0;g.dy=0;
    g.ux=m[3]/(det*view[0]);g.uy=-m[2]/(det*view[1]);
    g.vx=-m[1]/(det*view[0]);g.vy=m[0]/(det*view[1]);
    g.cx=x1-x0;g.cy=y1-y0;g.radius=r0;g.dr=r1-r0;
    g.a=g.cx*g.cx+g.cy*g.cy-g.dr*g.dr;
    return g;
}
function _ku_radialSpan(g,y,x,end){
    var px=x+0.5-g.x,py=y+0.5-g.y;
    var u=px*g.ux+py*g.uy,v=px*g.vx+py*g.vy;
    // Most game glows share a center. Advance the squared radius by
    // differences and send each constant-color run as one clipped span.
    if(g.cx===0 && g.cy===0){
        var r2=u*u+v*v,step=g.ux*g.ux+g.vx*g.vx;
        var delta=2*(u*g.ux+v*g.vx)+step,lo=x,last=-1;
        while(x<end){
            var t0=(Math.sqrt(Math.max(0,r2))-g.radius)/g.dr;
            var ink=Math.floor(Math.round(Math.max(0,Math.min(1,t0))*16711680)/65536);
            if(ink!==last){
                if(last>=0)toolbox(27,y*65536+lo,x-lo,last*65536);
                last=ink;lo=x;
            }
            r2+=delta;delta+=2*step;x++;
        }
        if(last>=0)toolbox(27,y*65536+lo,x-lo,last*65536);
        return;
    }
    while(x<end){
        var b=u*g.cx+v*g.cy+g.radius*g.dr,c=u*u+v*v-g.radius*g.radius;
        var disc=b*b-g.a*c,t,other;
        if(disc>=0){
            if(g.a===0)t=b===0?-1:c/(2*b);
            else {
                var root=Math.sqrt(disc);
                t=(b+root)/g.a;other=(b-root)/g.a;
                if(g.radius+t*g.dr<0 || (other>t && g.radius+other*g.dr>=0))t=other;
            }
            if((g.a!==0 || b!==0) && g.radius+t*g.dr>=0)
                toolbox(27,y*65536+x,1,Math.round(Math.max(0,Math.min(1,t))*16711680));
        }
        u+=g.ux;v+=g.vx;x++;
    }
}
function _ku_lerpByte(a,b,t,shift){
    var lo=(a>>>shift)&255,hi=(b>>>shift)&255;
    return Math.round(lo+(hi-lo)*t);
}
function _ku_ramp(s,g,alpha){
    if(s.ramp!==g || s.revision!==g.rev){
        var left=g.stops,i,t,v,right;
        for(i=0;i<256;i++){
            t=i/255;
            while(left && left.next && left.next.t<=t)left=left.next;
            v=left?left.rgba:0;
            if(left && left.next && t>left.t){
                right=left.next;
                var f=(t-left.t)/(right.t-left.t);
                v=_ku_lerpByte(left.rgba,right.rgba,f,24)*16777216+_ku_lerpByte(left.rgba,right.rgba,f,16)*65536+
                    _ku_lerpByte(left.rgba,right.rgba,f,8)*256+_ku_lerpByte(left.rgba,right.rgba,f,0);
            }
            toolbox(26,i,v,0);
        }
        s.ramp=g;s.revision=g.rev;
    }
    toolbox(20,7,Math.round(g.dx*16711680),0);toolbox(20,8,alpha,0);
}
function _ku_paint(c,style){
    var s=_ku_canvas(c),alpha=Math.round(255*s.opacity);
    if(style && style.gradient){
        _ku_ramp(s,style,alpha);
        return {mode:27,g:style,active:alpha && style.valid};
    }
    if(typeof style==="number")return {mode:24,value:alpha*16777216+(style&255),active:alpha};
    var rgba=_ku_rgba(style);
    alpha=Math.round(((rgba>>>24)*alpha)/255);
    return {mode:21,value:alpha*16777216+(rgba&16777215),active:alpha};
}
function _ku_span(p,y,l,r){
    var x=Math.max(0,Math.ceil(l-0.5)),end=Math.min(800,Math.ceil(r-0.5));
    if(y<_ku_minY() || x>=end || !p.active)return;
    var v=p.value;
    if(p.mode===27 && p.g.radial){_ku_radialSpan(p.g,y,x,end);return;}
    if(p.mode===27)v=Math.round(((x+0.5-p.g.x)*p.g.dx+(y+0.5-p.g.y)*p.g.dy)*16711680);
    if(p.mode===23){
        toolbox(20,0,Math.round((p.u+(x+0.5)*p.ux+(y+0.5)*p.uy)*65536),0);
        toolbox(20,1,Math.round((p.v+(x+0.5)*p.vx+(y+0.5)*p.vy)*65536),0);
    }
    toolbox(p.mode,y*65536+x,end-x,v);
}
// Intersections are transient numeric triples [x, winding, next]. Keep a
// tail for left-to-right geometry to avoid rescanning the full list.
function _ku_hit(list,x,w){
    var hit=[x,w,null];
    if(!list[0]){list[0]=hit;list[1]=hit;return;}
    if(x>=list[1][0]){list[1][2]=hit;list[1]=hit;return;}
    if(x<list[0][0]){hit[2]=list[0];list[0]=hit;return;}
    var prev=list[0];while(prev[2] && prev[2][0]<=x)prev=prev[2];
    hit[2]=prev[2];prev[2]=hit;
}
function _ku_edge(list,a,b,y){
    if((a.y<=y && b.y>y)||(b.y<=y && a.y>y))
        _ku_hit(list,a.x+(y-a.y)*(b.x-a.x)/(b.y-a.y),b.y>a.y?1:-1);
}
function _ku_scan(path,paint,even){
    if(!paint.active || !path)return;
    var ymin=600,ymax=0,sub,pt;
    for(sub=path;sub;sub=sub.next){
        if(sub.box){ymin=Math.min(ymin,sub.box[1]);ymax=Math.max(ymax,sub.box[1]);}
        for(pt=sub.head;pt;pt=pt.next){ymin=Math.min(ymin,pt.y);ymax=Math.max(ymax,pt.y);}
    }
    var top=Math.max(0,Math.ceil(ymin-0.5)),bottom=Math.min(600,Math.ceil(ymax-0.5));
    for(var y=top;y<bottom;y++){
        var hits=[null,null];
        for(sub=path;sub;sub=sub.next){
            if(sub.box && (sub.head.y<=y+0.5)!==(sub.box[1]<=y+0.5)){
                var sign=sub.box[1]>sub.head.y?1:-1;
                _ku_hit(hits,sub.box[0],sign);
                _ku_hit(hits,sub.head.x,-sign);
            }
            for(pt=sub.head;pt && pt.next;pt=pt.next)_ku_edge(hits,pt,pt.next,y+0.5);
            if(sub.tail && sub.head)_ku_edge(hits,sub.tail,sub.head,y+0.5);
        }
        var winding=0,left=0;
        hits=hits[0];
        while(hits){
            var old=winding;winding=even?(winding?0:1):winding+hits[1];
            if(!old && winding)left=hits[0];
            if(old && !winding)_ku_span(paint,y,left,hits[0]);
            hits=hits[2];
        }
    }
}
function _ku_polygon(a,b,c,d,p){
    // Axis-aligned quads need just two bounds. Skip per-row edge lists
    // for gradients, translucent rectangles and unrotated atlas crops.
    if(!p.active)return;
    if(a[1]===b[1] && b[0]===c[0] && c[1]===d[1] && d[0]===a[0]){
        var top=Math.max(_ku_minY(),Math.ceil(Math.min(a[1],c[1])-0.5));
        var bottom=Math.min(600,Math.ceil(Math.max(a[1],c[1])-0.5));
        var left=Math.min(a[0],c[0]),right=Math.max(a[0],c[0]);
        for(var y=top;y<bottom;y++)_ku_span(p,y,left,right);
        return;
    }
    var d1={x:d[0],y:d[1],next:null},c1={x:c[0],y:c[1],next:d1};
    var b1={x:b[0],y:b[1],next:c1},a1={x:a[0],y:a[1],next:b1};
    _ku_scan({head:a1,tail:d1,next:null},p,false);
}
function _ku_fill(c,rule){
    var s=_ku_canvas(c),p=_ku_paint(c,c.fillStyle),o=s.oval;
    if(!o){_ku_scan(s.path,p,rule==="evenodd");return;}
    var x=o[0],y=o[1],rx=Math.abs(o[2]),ry=Math.abs(o[3]);
    if(!p.active || !rx || !ry)return;
    var top=Math.max(_ku_minY(),Math.ceil(y-ry-0.5)),bottom=Math.min(600,Math.ceil(y+ry-0.5));
    for(var row=top;row<bottom;row++){
        var d=(row+0.5-y)/ry,w=rx*Math.sqrt(Math.max(0,1-d*d));
        _ku_span(p,row,x-w,x+w);
    }
}
function _ku_rectPaint(c,x,y,w,h,p){
    if(w && h)_ku_polygon(_ku_coord(c,x,y),_ku_coord(c,x+w,y),_ku_coord(c,x+w,y+h),_ku_coord(c,x,y+h),p);
}
function _ku_fillRect(_ku_native,x,y,w,h,ink){
    var state=_ku_canvas(_ku_native),m=state.m,style=ink===undefined?_ku_native.fillStyle:ink;
    // Keep opaque axis-aligned rectangles on the original rectangle engine.
    if(state.composite==="source-over" && state.opacity===1 && !m[1] && !m[2] && (typeof style==="number" ||
        typeof style==="string" && (_ku_rgba(style)>>>24)===255 || style===undefined)){
        var a=_ku_coord(_ku_native,x,y),b=_ku_coord(_ku_native,x+w,y+h);
        var l=Math.ceil(Math.min(a[0],b[0])-0.5),r=Math.ceil(Math.max(a[0],b[0])-0.5);
        var t=Math.max(_ku_minY(),Math.ceil(Math.min(a[1],b[1])-0.5)),bottom=Math.ceil(Math.max(a[1],b[1])-0.5);
        if(l<r && t<bottom){
            _ku_native.save();_ku_native.setTransform(1,0,0,1,0,0);
            if(ink!==undefined)_ku_native.fillRect(l,t,r-l,bottom-t,ink);
            else _ku_native.fillRect(l,t,r-l,bottom-t);
            _ku_native.restore();
        }
    } else _ku_rectPaint(_ku_native,x,y,w,h,_ku_paint(_ku_native,style));
}
function _ku_clearRect(c,x,y,w,h){
    var mode=_ku_canvas(c).composite;
    if(mode!=="source-over")_ku_composite(c,"source-over");
    _ku_rectPaint(c,x,y,w,h,{mode:24,value:4278190080,active:1});
    if(mode!=="source-over")_ku_composite(c,mode);
}
function _ku_outline(c,a,b,p,width){
    var dx=b.x-a.x,dy=b.y-a.y,len=Math.hypot(dx,dy);
    if(!len)return;
    var nx=-dy*width/(2*len),ny=dx*width/(2*len);
    _ku_polygon([a.x+nx,a.y+ny],[b.x+nx,b.y+ny],[b.x-nx,b.y-ny],[a.x-nx,a.y-ny],p);
}
function _ku_stroke(c){
    var s=_ku_canvas(c),p=_ku_paint(c,c.strokeStyle),m=s.m,width=(c.lineWidth || 1)*Math.sqrt(Math.abs(m[0]*m[3]-m[1]*m[2]));
    if(s.oval)_ku_expandOval(s);
    for(var part=s.path;part;part=part.next){
        if(part.box){
            var h=part.head,b={x:part.box[0],y:h.y},d={x:h.x,y:part.box[1]},r={x:b.x,y:d.y};
            _ku_outline(c,h,b,p,width);_ku_outline(c,b,r,p,width);
            _ku_outline(c,r,d,p,width);_ku_outline(c,d,h,p,width);
        }
        for(var a=part.head;a && a.next;a=a.next)_ku_outline(c,a,a.next,p,width);
    }
}
function _ku_strokeBox(c,x,y,w,h){
    var thickness=c.lineWidth || 1,p=_ku_paint(c,c.strokeStyle),half=thickness/2;
    if(w<0){x+=w;w=-w;}if(h<0){y+=h;h=-h;}
    if(!w && !h)return;
    if(!w){_ku_rectPaint(c,x-half,y,thickness,h,p);return;}
    if(!h){_ku_rectPaint(c,x,y-half,w,thickness,p);return;}
    if(w<=thickness || h<=thickness){_ku_rectPaint(c,x-half,y-half,w+thickness,h+thickness,p);return;}
    _ku_rectPaint(c,x-half,y-half,w+thickness,thickness,p);
    _ku_rectPaint(c,x-half,y+h-half,w+thickness,thickness,p);
    _ku_rectPaint(c,x-half,y+half,thickness,h-thickness,p);
    _ku_rectPaint(c,x+w-half,y+half,thickness,h-thickness,p);
}
function _ku_blit(_ku_native,img,sx,sy,sw,sh,a,b,d,width,height){
    // Quantize the two edges together. Preserve the atlas crop and skip
    // offscreen quads before setting up either drawing engine.
    var left=Math.ceil(a[0]-0.5),top=Math.ceil(a[1]-0.5);
    var right=Math.ceil(b[0]-0.5),bottom=Math.ceil(d[1]-0.5);

    if(right<=0 || left>=800 || bottom<=_ku_minY() || top>=600 || right<=left || bottom<=top)return true;
    if(_ku_canvas(_ku_native).composite==="source-over" &&
       sx>=0 && sy>=0 && sx+sw<=width && sy+sh<=height &&
       sx===Math.floor(sx) && sy===Math.floor(sy) && sw===Math.floor(sw) && sh===Math.floor(sh) &&
       left>=-2048 && right-left<=2047 && bottom-top<=2047){
        // At 1:1 a full-screen background can be cropped exactly at Finder.
        var cut=Math.max(0,_ku_minY()-top);
        if(!cut || bottom-top===sh){
            _ku_native.save();_ku_native.setTransform(1,0,0,1,0,0);
            _ku_native.drawImage(img,sx,sy+cut,sw,sh-cut,left,top+cut,right-left,bottom-top-cut);
            _ku_native.restore();return true;
        }
    }
    return false;
}
// Preserve a direct 1:1 sheet view without allocating another framebuffer.
function _ku_stageSheet(c,surface,img,sx,sy,sw,sh,dx,dy,dw,dh){
    _ku_image(c,img,sx,sy,sw,sh,dx,dy,dw,dh);
    if(dx===0 && dy===0 && dw===sw && dh===sh && sw===surface.width && sh===surface.height &&
       sx>=0 && sy>=0 && sx+sw<=img.width && sy+sh<=img.height && typeof img.src==="string"){
        surface._kuSheet=img;surface._kuLeft=sx;surface._kuTop=sy;
    }
}
function _ku_sheetImage(c,img,sx,sy,sw,sh,dx,dy,dw,dh){
    if(!img._kuSheet)return _ku_image(c,img,sx,sy,sw,sh,dx,dy,dw,dh);
    if(dx===undefined){
        dx=sx;dy=sy;dw=sw===undefined?img.width:sw;dh=sh===undefined?img.height:sh;
        sx=0;sy=0;sw=img.width;sh=img.height;
    }
    if(sx<0 || sy<0 || sw<=0 || sh<=0 || sx+sw>img.width || sy+sh>img.height)return;
    _ku_image(c,img._kuSheet,img._kuLeft+sx,img._kuTop+sy,sw,sh,dx,dy,dw,dh);
}
function _ku_image(_ku_native,img,sx,sy,sw,sh,dx,dy,dw,dh){
    var ref=img.src;
    if(typeof ref!=="string")return;
    var slot=Number(ref.slice(8)),desc=_ku_sheet(slot);
    if(!desc)return;
    var width=desc[0],height=desc[1];
    if(dx===undefined){dx=sx;dy=sy;dw=sw===undefined?width:sw;dh=sh===undefined?height:sh;sx=0;sy=0;sw=width;sh=height;}
    if(!(sw && sh && dw && dh))return;
    if(sw<0){sx+=sw;sw=-sw;}if(sh<0){sy+=sh;sh=-sh;}if(dw<0){dx+=dw;dw=-dw;}if(dh<0){dy+=dh;dh=-dh;}
    var a=_ku_coord(_ku_native,dx,dy),b=_ku_coord(_ku_native,dx+dw,dy),d=_ku_coord(_ku_native,dx,dy+dh);
    var ex=b[0]-a[0],ey=b[1]-a[1],fx=d[0]-a[0],fy=d[1]-a[1],det=ex*fy-ey*fx;
    if(!det)return;
    var opacity=_ku_canvas(_ku_native).opacity;
    if(!opacity)return;
    if(!ey && !fx && ex>0 && fy>0 && opacity===1 &&
       _ku_blit(_ku_native,img,sx,sy,sw,sh,a,b,d,width,height))return;
    var ux=sw*fy/det,uy=-sw*fx/det,vx=-sh*ey/det,vy=sh*ex/det;
    var p={mode:23,active:1,value:Math.round(255*opacity)*16777216,
        ux:ux,uy:uy,vx:vx,vy:vy,u:sx-ux*a[0]-uy*a[1],v:sy-vx*a[0]-vy*a[1]};
    toolbox(20,2,Math.round(ux*65536),0);toolbox(20,3,Math.round(vx*65536),0);
    toolbox(20,4,desc[2],0);toolbox(20,5,width,0);toolbox(20,6,height,0);
    _ku_polygon(a,b,[b[0]+fx,b[1]+fy],d,p);
}
function _ku_textPaint(c,text,x,y,maxWidth){
    var str=String(text),font=_ku_canvas(c).fontSpec,px=parseInt(font,10);
    if(!(px>0))px=8;
    var sy=px/8,sx=sy;
    if(maxWidth>0 && str.length*px>maxWidth)sx=maxWidth/(str.length*8);
    var state=_ku_canvas(c),m=state.m,view=_ku_view(),style=c.fillStyle;
    var direct=state.opacity===1 && state.composite==="source-over" && m[0]===1 && m[3]===1 && !m[1] && !m[2] &&
        view[0]===1 && view[1]===1 && (typeof style==="number" ||
        (typeof style==="string" && strByte(style,0)===35 && (style.length===7 || style.length===4)));
    if(direct && sx===sy && px%8===0 && px<=120 && str.length<=64 && !maxWidth &&
       y+m[5]+view[3]-px>=_ku_minY() && y+m[5]+view[3]<600 && x+m[4]+view[2]>=-2048 &&
       x+m[4]+view[2]<800 && c.textBaseline!=="hanging"){
        c.save();c.setTransform(1,0,0,1,0,0);
        c.fillText(str,Math.ceil(x+m[4]+view[2]-0.5),Math.ceil(y+m[5]+view[3]-0.5));
        c.restore();return;
    }
    if(c.textAlign==="center")x-=str.length*4*sx;
    if(c.textAlign==="right" || c.textAlign==="end")x-=str.length*8*sx;
    if(c.textBaseline==="middle")y-=4*sy;
    else if(c.textBaseline!=="top" && c.textBaseline!=="hanging")y-=8*sy;
    if(direct){
        x+=m[4]+view[2];y+=m[5]+view[3];
        c.save();c.setTransform(1,0,0,1,0,0);
    }
    var p=direct?null:_ku_paint(c,style);
    var data=_ku_fontRuns();
    for(var i=0;i<str.length;i++){
        var code=strByte(str,i)-32;
        if(code<0 || code>=95)code=95;
        var runs=data[code>>2],idx=code&3;
        var start=strByte(runs,idx)-48,end=strByte(runs,idx+1)-48;
        var pen=x+i*8*sx;
        if(direct && (pen>=800 || pen+8*sx<=0))continue;
        for(var j=start;j<end;j++){
            var pos=strByte(runs,5+j*2)-48,len=strByte(runs,6+j*2)-48;
            var l=pen+(pos&7)*sx,t=y+(pos>>3)*sy;
            if(direct){
                var a=Math.ceil(l-0.5),b=Math.max(_ku_minY(),Math.ceil(t-0.5));
                var w=Math.ceil(l+len*sx-0.5)-a,h=Math.ceil(t+sy-0.5)-b;
                if(w>0 && h>0 && b<600)c.fillRect(a,b,w,h);
            }else _ku_rectPaint(c,l,t,len*sx,sy,p);
        }
    }
    if(direct)c.restore();
}

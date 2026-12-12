// Radian reduction and polynomials execute on the Value64 arithmetic unit.
// Reduce to the nearest quadrant before evaluating either Taylor series.
function _ku_trig(x, cosine) {
    x = Number(x);
    if (!isFinite(x)) return NaN;
    if (x === 0) return cosine ? 1 : x;
    if (Math.abs(x) > 1048576) return _ku_largeTrig(x, cosine);
    var q = Math.floor(x * 0.6366197723675814 + 0.5);
    var r = (x - q * 1.5707963267341256) - q * 6.077100506506192e-11;
    var z = r*r, quadrant = (q + cosine) & 3, v;
    if (quadrant & 1) {
        v = 1 + z*(-0.5 + z*(0.041666666666666664 + z*(-0.001388888888888889
            + z*(2.48015873015873e-5 + z*(-2.755731922398589e-7 + z*(2.08767569878681e-9 - z*1.147074559772973e-11))))));
    } else {
        v = r + r*z*(-0.16666666666666666 + z*(0.008333333333333333
            + z*(-0.0001984126984126984 + z*(2.7557319223985893e-6
            + z*(-2.505210838544172e-8 + z*1.6059043836821613e-10)))));
    }
    return quadrant & 2 ? -v : v;
}
// For large binary64 arguments, keep the quadrant and fractional turn from
// x * (2/pi). Each partial product uses exact integer arithmetic in base 2^20.
// The 60 fractional digits cover the largest finite exponent plus guard digits.
function _ku_largeTrig(x, cosine) {
    var digits = [667544,224846,278866,654375,359711,341213,789942,169369,246841,16894,333370,777915,808475,468078,238628,905952,25746,977417,858401,851485,963019,76199,257672,144885,191412,296169,640770,439391,517139,627158,235573,211444,641093,1018813,1020547,729080,622589,918936,65266,987531,368806,860013,223212,993227,39796,1001023,420325,1042989,479867,706539,941847,736519,237432,676498,960191,745393,129237,854102,13060,457851];
    var base=1048576, m=Math.abs(x), exponent=0, i, j, col, carry=0;
    while(m>=base){m=m/base;exponent++;}
    var mant=[];
    for(i=0;i<4;i++){mant[i]=Math.floor(m);m=(m-mant[i])*base;}
    var fraction=0, quadrant=0;
    for(col=-6;col<=0;col++){
        var total=carry;
        for(i=0;i<4;i++){
            j=exponent-i-col-1;
            if(j>=0 && j<digits.length) total=total+mant[i]*digits[j];
        }
        carry=Math.floor(total/base);
        var digit=total-carry*base;
        if(col===0) quadrant=digit%4;
        else fraction=(digit+fraction)/base;
    }
    if(fraction>0.5){fraction=fraction-1;quadrant++;}
    if(x<0){quadrant=-quadrant;fraction=-fraction;}
    quadrant=(quadrant+cosine)&3;
    var angle=fraction*1.5707963267948966;
    var val=_ku_trig(angle, quadrant&1);
    return quadrant&2 ? -val : val;
}
function _ku_mathSin(x) {return _ku_trig(x,0);}
function _ku_mathCos(x) {return _ku_trig(x,1);}
function _ku_mathAtan2(y,x) {
    x=Number(x); y=Number(y);
    if (x!==x || y!==y) return NaN;
    var pi=3.141592653589793, ax=Math.abs(x), ay=Math.abs(y);
    var negY=y<0 || (y===0 && 1/y<0);
    if (y===0) {
        if (x<0 || (x===0 && 1/x<0)) return negY ? -pi : pi;
        return y;
    }
    if (x===0) return negY ? -pi/2 : pi/2;
    var t=ax===Infinity && ay===Infinity ? 1 : (ax>=ay ? ay/ax : ax/ay);
    var adjust=t>0.41421356237309503;
    if (adjust) t=(t-1)/(t+1);
    var z=-t*t, term=t, angle=t, k;
    for (k=3;k<=41;k+=2) {term=term*z;angle=angle+term/k;}
    if (adjust) angle=pi/4+angle;
    if (ay>ax) angle=pi/2-angle;
    if (x<0) angle=pi-angle;
    return negY ? -angle : angle;
}
function _ku_mathTan(x) {
    x=Number(x);
    return _ku_trig(x,0)/_ku_trig(x,1);
}
function _ku_mathAtan(x) {return _ku_mathAtan2(x,1);}
// Compute the complementary leg without subtracting nearly equal squares.
function _ku_unitLeg(x) {
    if (!(Math.abs(x)<=1)) return NaN;
    return Math.sqrt((1-x)*(1+x));
}
function _ku_mathAsin(x) {
    x=Number(x);
    return _ku_mathAtan2(x,_ku_unitLeg(x));
}
function _ku_mathAcos(x) {
    x=Number(x);
    return _ku_mathAtan2(_ku_unitLeg(x),x);
}
function _ku_mathHypot(args) {
    var scale=0, sum=0, invalid=false, i, x, r;
    for (i=0;i<args.length;i++) {
        x=Math.abs(Number(args[i]));
        if (x===Infinity) return Infinity;
        if (x!==x) invalid=true;
        else if (x>scale) {r=scale/x;sum=1+sum*r*r;scale=x;}
        else if (x>0) {r=x/scale;sum=sum+r*r;}
    }
    if (invalid) return NaN;
    if (scale===0) return 0;
    var root=Math.sqrt(sum);
    // The native game sqrt supplies a fixed-point seed.
    root=(root+sum/root)*0.5;
    root=(root+sum/root)*0.5;
    return scale*root;
}
function _ku_mathPow(x,y) {
    x=Number(x);y=Number(y);
    if (y===0) return 1;
    if (x!==x || y!==y) return NaN;
    var ax=Math.abs(x), ay=Math.abs(y);
    if (ay===Infinity) {
        if (ax===1) return NaN;
        return (ax>1)===(y>0) ? Infinity : 0;
    }
    var odd=ay%2===1, sign=x<0 || (x===0 && 1/x<0);
    if (ax===0 || ax===Infinity) {
        var special=y<0 ? 1/ax : ax;
        return odd && sign ? -special : special;
    }
    var whole=Math.floor(ay);
    if (x<0 && whole!==ay) return NaN;
    var base=y<0 ? 1/ax : ax, result=1;
    if (whole===ay) {
        while (whole>0) {
            if (whole%2===1) result=result*base;
            whole=Math.floor(whole/2);
            if (whole>0) base=base*base;
        }
        return odd && sign ? -result : result;
    }
    // log via atanh on a normalized mantissa, then exp on a reduced argument.
    var e=0, m=ax, ln2=0.6931471805599453;
    while(m>1.4142135623730951){m=m*0.5;e++;}
    while(m<0.7071067811865476){m=m*2;e--;}
    var t=(m-1)/(m+1), z=t*t, term=t, series=t, k;
    for(k=3;k<=25;k+=2){term=term*z;series=series+term/k;}
    var v=y*(2*series+e*ln2);
    if(v>709.782712893384) return Infinity;
    if(v< -745.1332191019411) return 0;
    e=Math.floor(v/ln2+0.5);
    var r=v-e*ln2;
    result=1;term=1;
    for(k=1;k<=16;k++){term=term*r/k;result=result+term;}
    while(e>0){result=result*2;e--;}
    while(e<0){result=result*0.5;e++;}
    return result;
}

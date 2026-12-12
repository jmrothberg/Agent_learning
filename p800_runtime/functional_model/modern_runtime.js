// Private runtime for explicitly versioned KU5P source. Internal page arrays
// and records are ordinary VM objects, traced from their live owners.
var _ku_tdz = {};
var _ku_pending = false;
var _ku_error;
var _ku_byteTop = 0;
var _ku_receiver;

function _ku_fail(name) {
    _ku_error = {
        name: name
    };
    _ku_pending = true;
    return undefined;
}

function _ku_read(value) {
    if (value === _ku_tdz) return _ku_fail("ReferenceError");
    return value;
}

function _ku_array() {
    return {
        kind: 1,
        root: {
            data: [],
            mask: 0
        },
        span: 32,
        length: 0
    };
}

function _ku_object() {
    return {
        kind: 2,
        buckets: []
    };
}

function _ku_index(key) {
    var n = typeof key === "number" ? key : Number(key);
    if (n < 0 || n >= 4294967295 || Math.floor(n) !== n) return -1;
    if (typeof key === "string" && String(n) !== key) return -1;
    return n;
}

function _ku_page(a, i, write) {
    var span = a.span,
        node = a.root,
        pos;
    if (!write && i >= span) return undefined;
    while (i >= span) {
        node = [node];
        span = span * 32;
    }
    if (write) {
        a.root = node;
        a.span = span;
    }
    while (span > 32) {
        span = span / 32;
        pos = Math.floor(i / span) % 32;
        if (node[pos] === undefined) {
            if (!write) return undefined;
            node[pos] = span === 32 ? {
                data: [],
                mask: 0
            } : [];
        }
        node = node[pos];
    }
    return node;
}
// Compare complete keys in each collision chain. The hash selects a bucket.
function _ku_entry(o, k, create) {
    var h = 0,
        i = 0,
        e;
    for (i = 0; i < k.length; i++) h = (h * 31 + _ku_code(k, i)) & 31;
    e = o.buckets[h];
    while (e !== undefined) {
        if (_ku_same(e.key, k)) return e;
        e = e.next;
    }
    if (create) {
        e = {
            key: k,
            next: o.buckets[h],
            value: undefined
        };
        o.buckets[h] = e;
        _ku_recordInsertion(o, e);
    }
    return e;
}

function _ku_get(o, k) {
    var i, p;
    if (o === undefined || o === null) return _ku_fail("TypeError");
    if (_ku_isText(o)) {
        if (k === "length") return o.length;
        i = _ku_index(k);
        return i >= 0 && i < o.length ? _ku_char(o, i) : undefined;
    }
    if (typeof o !== "object") return o[k];
    if (o.kind === 4) {
        if (k === "length" || k === "byteLength" || k === "BYTES_PER_ELEMENT") return o[k];
        return _ku_packedRead(o, k);
    }
    if (o.kind === 2) {
        p = _ku_entry(o, _ku_text(k), false);
        return p === undefined ? undefined : p.value;
    }
    if (o.kind !== 1) return o[k];
    if (k === "length") return o.length;
    i = _ku_index(k);
    if (i < 0) return o.props === undefined ? undefined : _ku_get(o.props,k);
    if (i >= o.length) return undefined;
    p = _ku_page(o, i, false);
    if (p === undefined || !(p.mask & (1 << (i % 32)))) return undefined;
    if (p.external & (1 << (i % 32))) {
        var word = p.base + 2 * (i % 32);
        return toolbox(13, word, 0, 0) + 65536 * toolbox(13, word+1, 0, 0);
    }
    return p.data[i % 32];
}

function _ku_set(o, k, v) {
    var i, p;
    if (o === undefined || o === null) return _ku_fail("TypeError");
    if (o.kind === 4) return _ku_packedWrite(o, k, v);
    if (o.kind === 2) {
        p = _ku_entry(o, _ku_text(k), true);
        p.value = v;
        return v;
    }
    if (o.kind !== 1) {
        o[k] = v;
        return v;
    }
    if (k === "length") {
        i = Number(v);
        if (i < 0 || i > 4294967295 || i !== Math.floor(i)) return _ku_fail("RangeError");
        // Discard truncated elements so extending the array exposes holes.
        if (i < o.length) _ku_trim(o.root, o.span, i);
        o.length = i;
        return v;
    }
    i = _ku_index(k);
    if (i < 0) {
        if (o.props === undefined) o.props = _ku_object();
        return _ku_set(o.props,k,v);
    }
    p = _ku_page(o, i, true);
    var lane = 1 << (i % 32);
    // Keep the first 128 slots and general references on chip. Large numeric
    // pages use the application's private HyperRAM arena when space permits.
    if (i >= 128 && typeof v === "number" && (v >>> 0) === v &&
        (p.base !== undefined || _ku_byteTop <= 16777216 - 64)) {
        if (p.base === undefined) {
            p.base = _ku_byteTop;
            _ku_byteTop = _ku_byteTop + 64;
        }
        var word = p.base + 2 * (i % 32);
        toolbox(14,word,v & 65535,3);
        toolbox(14,word+1,v >>> 16,3);
        p.external = (p.external | 0) | lane;
        p.data[i % 32] = undefined;
    } else {
        p.external = (p.external | 0) & ~lane;
        p.data[i % 32] = v;
    }
    p.mask = p.mask | (1 << (i % 32));
    if (i >= o.length) o.length = i + 1;
    return v;
}

function _ku_push(a, v) {
    _ku_set(a, a.length, v);
    return a.length;
}

function _ku_pop(a) {
    if (a.length === 0) return undefined;
    var n = a.length - 1,
        v = _ku_get(a, n);
    _ku_set(a, "length", n);
    return v;
}

function _ku_at(a, i) {
    i = Math.trunc(Number(i));
    if (i !== i) i = 0;
    if (i < 0) i = a.length + i;
    if (i < 0 || i >= a.length) return undefined;
    return _ku_isText(a) ? _ku_char(a, i) : _ku_get(a, i);
}

function _ku_includes(a, v, start) {
    var i = Math.trunc(Number(start));
    if (i !== i) i = 0;
    if (_ku_isText(a)) return _ku_flat(a).includes(_ku_flat(v), i);
    if (i < 0) i = Math.max(0, a.length + i);
    for (; i < a.length; i++) {
        var e = _ku_get(a, i);
        if (_ku_same(e, v) || (e !== e && v !== v)) return true;
    }
    return false;
}

function _ku_equal(a, b) {
    if (_ku_same(a, b)) return true;
    if (a !== null && b !== null && a !== undefined && b !== undefined) {
        var ao = typeof a === "object" && !_ku_isText(a),
            bo = typeof b === "object" && !_ku_isText(b);
        if (ao && bo) return false;
        if (ao) a = _ku_primitive(a);
        if (bo) b = _ku_primitive(b);
    }
    a = _ku_flat(a);
    b = _ku_flat(b);
    if (a === null || a === undefined) return b === null || b === undefined;
    if (b === null || b === undefined) return false;
    var ta = typeof a,
        tb = typeof b;
    if (ta === tb) return false;
    if (ta === "boolean") return _ku_equal(a ? 1 : 0, b);
    if (tb === "boolean") return _ku_equal(a, b ? 1 : 0);
    if (ta === "number" && tb === "string") return a === Number(b);
    if (tb === "number" && ta === "string") return Number(a) === b;
    return false;
}

// New text is a pair of references to existing text. The native object
// collector traces both children. Literals remain in the permanent name bank.
function _ku_isText(x) {
    return typeof x === "string" || (x !== null && typeof x === "object" && x.kind === 3);
}

function _ku_type(x) {
    if (_ku_isText(x)) return "string";
    return typeof x;
}

function _ku_concat(a, b) {
    if (!_ku_isText(a)) a = _ku_text(a);
    if (!_ku_isText(b)) b = _ku_text(b);
    if (!a.length) return b;
    if (!b.length) return a;
    return {
        kind: 3,
        left: a,
        right: b,
        length: a.length + b.length
    };
}

function _ku_add(a, b) {
    a = _ku_primitive(a);
    b = _ku_primitive(b);
    if (_ku_isText(a) || _ku_isText(b)) return _ku_concat(a, b);
    return a + b;
}

function _ku_code(s, i) {
    while (typeof s !== "string") {
        if (i < s.left.length) s = s.left;
        else {
            i = i - s.left.length;
            s = s.right;
        }
    }
    return strByte(s, i);
}

function _ku_char(s, i) {
    while (typeof s !== "string") {
        if (i < s.left.length) s = s.left;
        else {
            i = i - s.left.length;
            s = s.right;
        }
    }
    return s.charAt(i);
}

function _ku_cmp(a, b) {
    var i, n = Math.min(a.length, b.length),
        x, y;
    for (i = 0; i < n; i++) {
        x = _ku_code(a, i);
        y = _ku_code(b, i);
        if (x !== y) return x - y;
    }
    return a.length - b.length;
}

function _ku_same(a, b) {
    if (a === b) return true;
    if (_ku_isText(a) && _ku_isText(b)) return a.length === b.length && _ku_cmp(a, b) === 0;
    return false;
}

function _ku_flat(a) {
    if (typeof a === "string" || !_ku_isText(a)) return a;
    if (a.length > 20480) return _ku_fail("RangeError");
    for (var i = 0; i < a.length; i++) stgWrite(360448 + i, _ku_code(a, i));
    return stringFromBytes(360448, a.length, 1);
}
// Addresses are words relative to the upper 32 MiB HyperRAM partition.

// Binary32 stored as two little-endian Toolbox words. Scale by powers of
// two so the only rounding is the final nearest-even mantissa conversion.
function _ku_floatStore(p,x) {
    var sign=x<0 || (x===0 && 1/x<0) ? 32768:0;
    var a=Math.abs(x),e=127,m=0,t=0;
    if(a!==a){e=255;m=4194304;}
    else if(a===0)e=0;
    else if(a>=3.402823669209385e38)e=255;
    else {
        while(a>=256){a=a/256;e=e+8;}
        while(a>=2){a=a/2;e++;}
        while(a<0.00390625 && e>8){a=a*256;e=e-8;}
        while(a<1 && e>1){a=a*2;e--;}
        if(a<1)e=0;
        else a=a-1;
        t=a*8388608;m=Math.floor(t);
        if(t-m>0.5 || (t-m===0.5 && (m&1)))m++;
        if(m===8388608){m=0;e++;}
    }
    toolbox(14,p,m&65535,3);
    toolbox(14,p+1,sign+e*128+(m>>>16),3);
}

function _ku_floatLoad(p) {
    var hi=toolbox(13,p+1,0,0),e=(hi>>>7)&255;
    var m=(hi&127)*65536+toolbox(13,p,0,0);
    var a=m/8388608;
    if(e===255)return m?0/0:(hi&32768?-1:1)/0;
    if(e)a=a+1;
    else if(!m)return hi&32768?-0:0;
    else e=1;
    while(e>=135){a=a*256;e=e-8;}
    while(e>127){a=a*2;e--;}
    while(e<=119){a=a/256;e=e+8;}
    while(e<127){a=a/2;e++;}
    return hi&32768?-a:a;
}

function _ku_packedRead(o, key) {
    var i = typeof key==="number" && key===(key>>>0) ? key : _ku_index(key);
    if (i < 0 || i >= o.length) return undefined;
    if (o.width === 4) {
        var at=o.base+i*2;
        if (o.signed===null) return _ku_floatLoad(at);
        var high=toolbox(13,at+1,0,0);
        if (o.signed && high>=32768) high-=65536;
        return high*65536+toolbox(13,at,0,0);
    }
    if (o.width === 1) return (toolbox(13,o.base+(i>>>1),0,0) >>> ((i&1)*8)) & 255;
    var value = toolbox(13,o.base+i,0,0);
    return o.signed && value >= 32768 ? value-65536 : value;
}

function _ku_packedWrite(o, key, value) {
    var i = typeof key==="number" && key===(key>>>0) ? key : _ku_index(key);
    if (i >= 0 && i < o.length) {
        if (o.width === 4) {
            var at=o.base+i*2, v=Number(value);
            if (o.signed===null) _ku_floatStore(at,v);
            else {
                toolbox(14,at,v&65535,3);
                toolbox(14,at+1,v>>>16,3);
            }
        }
        else if (o.width === 1) toolbox(14,o.base+(i>>>1),(Number(value)&255)<<((i&1)*8),1<<(i&1));
        else toolbox(14,o.base+i,Number(value)&65535,3);
    }
    return value;
}

function _ku_packed(size, width, signed) {
    var copy = size !== null && typeof size === "object";
    var n = Math.trunc(Number(copy ? _ku_get(size, "length") : size)), start = _ku_byteTop;
    if (n !== n) n = 0;
    if (copy && n < 0) n = 0;
    var words = Math.ceil(n*width/2);
    if (n < 0 || words > 16777216-start) return _ku_fail("RangeError");
    if (words && toolbox(15,start,0,words) !== words) return _ku_fail("RangeError");
    _ku_byteTop = start+words;
    var buffer = {kind:4, base:start, length:n, width:width, signed:signed,
                  byteLength:n*width, BYTES_PER_ELEMENT:width};
    if (copy) for (var i=0; i<n; i++) _ku_packedWrite(buffer, i, _ku_get(size, i));
    return buffer;
}

function _ku_spread(a, values) {
    var seq = _ku_sequence(values);
    if (_ku_pending) return;
    for (var i=0; i<seq.length; i++) _ku_push(a,_ku_get(seq,i));
}

function _ku_slice(a, start, end) {
    var first=_ku_bound(start,a.length), last=end===undefined?a.length:_ku_bound(end,a.length);
    if (_ku_isText(a)) return _ku_flat(a).slice(first,last);
    var result=_ku_array();
    for (var i=first;i<last;i++) {
        if (_ku_present(a,i)) _ku_set(result,i-first,_ku_get(a,i));
    }
    result.length=Math.max(0,last-first);
    return result;
}

function _ku_moveSlot(a, from, to) {
    if (_ku_present(a,from)) _ku_set(a,to,_ku_get(a,from));
    else {
        var page=_ku_page(a,to,false);
        if (page!==undefined) {
            page.mask=page.mask & ~(1<<(to%32));
            page.data[to%32]=undefined;
        }
    }
}

function _ku_splice(a, argc, start, count, items) {
    var n=a.length, first=_ku_bound(start,n), i;
    var amount=argc===0?0:argc===1?n-first:Math.trunc(_ku_number(count));
    if (amount!==amount) amount=0;
    amount=Math.max(0,Math.min(n-first,amount));
    var removed=_ku_slice(a,first,first+amount), delta=items.length-amount;
    if (delta>0) {
        for (i=n-1;i>=first+amount;i--) _ku_moveSlot(a,i,i+delta);
    } else if (delta<0) {
        for (i=first+amount;i<n;i++) _ku_moveSlot(a,i,i+delta);
    }
    for(i=0;i<items.length;i++) _ku_set(a,first+i,items[i]);
    _ku_set(a,"length",n+delta);
    return removed;
}

function _ku_shift(a) {
    if (!a.length) return undefined;
    var first=_ku_get(a,0);
    _ku_splice(a,2,0,1,[]);
    return first;
}

function _ku_unshift(a, items) {
    if (items.length) _ku_splice(a,2,0,0,items);
    return a.length;
}

function _ku_iter(a, fn, mode) {
    var n = a.length,
        i, v, answer, output = undefined;
    if (mode === 0 || mode === 1) output = _ku_array();
    for (i = 0; i < n; i++) {
        var p = _ku_page(a, i, false);
        if (mode < 4 && (p === undefined || !(p.mask & (1 << (i % 32))))) continue;
        v = _ku_get(a, i);
        answer = fn(v, i, a);
        if (_ku_pending) return undefined;
        if (mode === 0) _ku_set(output, i, answer);
        if (mode === 1 && answer) _ku_push(output, v);
        if (mode === 2 && answer) return true;
        if (mode === 3 && !answer) return false;
        if (mode === 4 && answer) return i;
    }
    if (mode === 0) output.length = n;
    if (mode < 2) return output;
    if (mode === 4) return -1;
    return mode === 3;
}

function _ku_trim(node, span, keep) {
    if (node === undefined || keep >= span) return;
    var k, child;
    if (span === 32) {
        for (k = keep; k < 32; k++) {
            node.data[k] = undefined;
            node.mask = node.mask & ~(1 << k);
        }
    } else {
        child = span / 32;
        for (k = Math.floor(keep / child); k < node.length; k++) {
            if (k * child >= keep) node[k] = undefined;
            else _ku_trim(node[k], child, keep - k * child);
        }
    }
}

function _ku_isArray(x) {
    return typeof x === "object" && x !== null && x.kind === 1;
}

function _ku_join(a, sep) {
    if (a.joining) return "";
    a.joining = true;
    var i, v, out = "";
    for (i = 0; i < a.length; i++) {
        if (i) out = _ku_concat(out, sep);
        v = _ku_get(a, i);
        if (v !== null && v !== undefined) out = _ku_concat(out, _ku_primitive(v));
    }
    a.joining = false;
    return out;
}

function _ku_primitive(x) {
    if (x === null || typeof x !== "object" || _ku_isText(x)) return x;
    if (x.kind === 1 || x.kind === 4) return _ku_join(x, ",");
    return "[object Object]";
}

function _ku_order(a, b, op) {
    a = _ku_primitive(a);
    b = _ku_primitive(b);
    if (_ku_isText(a) && _ku_isText(b)) {
        a = _ku_cmp(a, b);
        b = 0;
    } else {
        a = Number(_ku_flat(a));
        b = Number(_ku_flat(b));
    }
    if (op === 0) return a < b;
    if (op === 1) return a > b;
    if (a !== a || b !== b) return false;
    if (op === 2) return a <= b;
    return a >= b;
}

// Convert common integer keys without interning every formatted value in the
// permanent name table. The ten digit strings are shared by every number.
function _ku_text(value) {
    value=_ku_primitive(value);
    if(_ku_isText(value))return value;
    if(typeof value!=="number" || !Number.isSafeInteger(value))return String(value);
    if(value===0)return "0";
    var neg=value<0,n=neg?-value:value,text="",digits="0123456789",d;
    while(n>0){
        d=n%10;
        text=_ku_concat(digits.charAt(d),text);
        n=(n-d)/10;
    }
    return neg?_ku_concat("-",text):text;
}
function _ku_number(value) {return Number(_ku_flat(_ku_primitive(value)));}

function _ku_toString(value) {
    if (typeof value === "number" || typeof value === "boolean" || _ku_isText(value))
        return _ku_text(value);
    var method = _ku_get(value, "toString");
    if (_ku_pending) return undefined;
    if (typeof method !== "function") return _ku_fail("TypeError");
    var saved = _ku_receiver;
    _ku_receiver = value;
    var result = method();
    _ku_receiver = saved;
    return result;
}

function _ku_present(a, i) {
    if (a.kind !== 1) return i >= 0 && i < a.length;
    var p = _ku_page(a, i, false);
    return p !== undefined && (p.mask & (1 << (i % 32))) !== 0;
}

function _ku_sequence(a) {
    if (_ku_isText(a) || _ku_isArray(a)) return a;
    if (a !== null && a !== undefined && a.kind === 4) return a;
    if (a !== null && a !== undefined && a.kind === 5) return a.items;
    return _ku_fail("TypeError");
}

function _ku_find(a, fn) {
    var n = a.length, i, v, match;
    if (typeof fn !== "function") return _ku_fail("TypeError");
    for (i = 0; i < n; i++) {
        v = _ku_get(a, i);
        match = fn(v, i, a);
        if (_ku_pending) return undefined;
        if (match) return v;
    }
    return undefined;
}

function _ku_flatMap(a, fn) {
    var out = _ku_array(), n = a.length, i, j, v;
    if (typeof fn !== "function") return _ku_fail("TypeError");
    for (i = 0; i < n; i++) {
        if (!_ku_present(a, i)) continue;
        v = fn(_ku_get(a, i), i, a);
        if (_ku_pending) return undefined;
        if (_ku_isArray(v)) {
            for (j = 0; j < v.length; j++) {
                if (_ku_present(v, j)) _ku_push(out, _ku_get(v, j));
            }
        } else _ku_push(out, v);
    }
    return out;
}

function _ku_bound(value, length) {
    var i = Math.trunc(_ku_number(value));
    if (i !== i) return 0;
    return i < 0 ? Math.max(0, length + i) : Math.min(i, length);
}

// Clear a map or queue with the memory engine. Only the two unaligned
// boundary bytes need masked writes, so adjacent cells are preserved.
function _ku_packedFill(a,value,i,stop) {
    if(!(i<stop))return a;
    if(a.width===4){while(i<stop){_ku_packedWrite(a,i,value);i++;}return a;}
    var v=Number(value)&65535;
    if(a.width===1){
        v=(v&255)*257;
        if(i&1){_ku_packedWrite(a,i,v);i++;}
        if(i<stop && (stop&1)){stop--;_ku_packedWrite(a,stop,v);}
        i=i>>>1;stop=stop>>>1;
    }
    if(i<stop && toolbox(15,a.base+i,v,stop-i)!==stop-i)runtimeFault(5);
    return a;
}

function _ku_arrayFill(a, value, start, end) {
    var n = a.length, i = _ku_bound(start, n);
    var stop = end === undefined ? n : _ku_bound(end, n);
    if(a.kind===4)return _ku_packedFill(a,value,i,stop);
    for (; i < stop; i++) _ku_set(a, i, value);
    return a;
}

function _ku_sort(a, fn) {
    if (fn !== undefined && typeof fn !== "function") return _ku_fail("TypeError");
    var items = _ku_array(), n = a.length, undefs = 0, i, j, v, previous, cmp;
    for (i = 0; i < n; i++) {
        if (!_ku_present(a, i)) continue;
        v = _ku_get(a, i);
        if (v === undefined) undefs++;
        else _ku_push(items, v);
    }
    // Merge in encounter order. Equal or unordered comparisons retain the left item.
    // Keep the source untouched until all user callbacks have completed.
    var scratch = _ku_array(), width, left, right, mid, end, out, second, swap;
    for (width = 1; width < items.length; width *= 2) {
        for (left = 0; left < items.length; left += width*2) {
            mid = Math.min(left + width, items.length);
            end = Math.min(mid + width, items.length);
            i = left;
            right = mid;
            for (out = left; out < end; out++) {
                if (i >= mid) v = _ku_get(items, right++);
                else if (right >= end) v = _ku_get(items, i++);
                else {
                    previous = _ku_get(items, i);
                    second = _ku_get(items, right);
                    cmp = fn === undefined ? _ku_cmp(_ku_text(previous), _ku_text(second)) : _ku_number(fn(previous, second));
                    if (_ku_pending) return undefined;
                    if (cmp > 0) {v = second; right++;}
                    else {v = previous; i++;}
                }
                _ku_set(scratch, out, v);
            }
        }
        swap = items; items = scratch; scratch = swap;
    }
    for (i = 0; i < items.length; i++) _ku_set(a, i, _ku_get(items, i));
    for (j = 0; j < undefs; j++) _ku_set(a, i++, undefined);
    // Remove the old tail without changing any elements added by a comparator.
    for (; i < n; i++) {
        var p = _ku_page(a, i, false);
        if (p !== undefined) {
            p.mask = p.mask & ~(1 << (i % 32));
            p.data[i % 32] = undefined;
        }
    }
    return a;
}

function _ku_setHas(s, v) {
    if (s.kind !== 5) return _ku_fail("TypeError");
    return _ku_includes(s.items, v, 0);
}

function _ku_setAdd(s, v) {
    if (!_ku_setHas(s, v) && !_ku_pending) {
        _ku_push(s.items, v === 0 ? 0 : v);
        s.size = s.items.length;
    }
    return s;
}

function _ku_newSet(source) {
    var s = {kind:5, items:_ku_array(), size:0}, i;
    if (source !== undefined && source !== null) {
        source = _ku_sequence(source);
        if (_ku_pending) return undefined;
        for (i = 0; i < source.length; i++) _ku_setAdd(s, _ku_get(source, i));
    }
    return s;
}

function _ku_from(source, fn, receiver) {
    if (source === null || source === undefined) return _ku_fail("TypeError");
    if (fn !== undefined && typeof fn !== "function") return _ku_fail("TypeError");
    if (source.kind === 5) source = source.items;
    var result = _ku_array(), n = Math.floor(_ku_number(_ku_get(source, "length"))), i, v;
    if (n > 4294967295) return _ku_fail("RangeError");
    for (i = 0; i < n; i++) {
        v = _ku_get(source, i);
        if (fn !== undefined) v = fn(v, i);
        if (_ku_pending) return undefined;
        _ku_push(result, v);
    }
    return result;
}

function _ku_keys(o, entries) {
    if (o === null || o === undefined) return _ku_fail("TypeError");
    var out = _ku_array(), nums = _ku_array(), names = _ku_array();
    var i, j, k, e, pair, props = o;
    if (_ku_isText(o) || o.kind === 1 || o.kind === 4) {
        for (i = 0; i < o.length; i++) {
            if (_ku_present(o, i)) _ku_push(out, _ku_text(i));
        }
        props = o.props;
    }
    if (props !== undefined && props.kind === 2) {
        e = props.first;
        while (e !== undefined) {
            k = _ku_index(_ku_flat(e.key));
            if (k < 0) _ku_push(names, e.key);
            else {
                j = nums.length;
                while (j > 0 && _ku_get(nums, j-1) > k) {
                    _ku_set(nums, j, _ku_get(nums, j-1));
                    j--;
                }
                _ku_set(nums, j, k);
            }
            e = e.after;
        }
        for (i = 0; i < nums.length; i++) _ku_push(out, _ku_text(_ku_get(nums, i)));
        for (i = 0; i < names.length; i++) _ku_push(out, _ku_get(names, i));
    }
    if (entries) {
        for (i = 0; i < out.length; i++) {
            k = _ku_get(out, i);
            pair = _ku_array();
            _ku_push(pair, k);
            _ku_push(pair, _ku_get(o, _ku_flat(k)));
            _ku_set(out, i, pair);
        }
    }
    return out;
}

function _ku_copy(target, source) {
    if (source === null || source === undefined) return target;
    var keys = _ku_keys(source, false), i, k;
    for (i = 0; i < keys.length; i++) {
        k = _ku_flat(_ku_get(keys, i));
        _ku_set(target, k, _ku_get(source, k));
    }
    return target;
}

function _ku_arrayRest(source, start) {
    var result = _ku_array(), i;
    for (i = start; i < source.length; i++) _ku_push(result, _ku_get(source, i));
    return result;
}

function _ku_objectRest(source, excluded) {
    var target = _ku_object(), keys = _ku_keys(source, false), i, k;
    for (i = 0; i < keys.length; i++) {
        k = _ku_get(keys, i);
        if (!_ku_includes(excluded, k, 0)) _ku_set(target, k, _ku_get(source, _ku_flat(k)));
    }
    return target;
}

function _ku_recordInsertion(object, entry) {
    if (object.last !== undefined) object.last.after = entry;
    else object.first = entry;
    object.last = entry;
}

function _ku_buffer(size,width,signed) {
    var copy=size!==null && typeof size==="object";
    var a=_ku_packed(copy?size.length:size,width,signed);
    if(!a) {runtimeFault(5);return undefined;}
    if(copy)for(var i=0;i<a.length;i++)_ku_packedWrite(a,i,_ku_fetch(size,i));
    return a;
}

function _ku_fetch(a,k) {
    if(a && a.kind===4 && a.BYTES_PER_ELEMENT) {
        if(k==="length" || k==="byteLength" || k==="BYTES_PER_ELEMENT")return a[k];
        return _ku_packedRead(a,k);
    }
    return a[k];
}

function _ku_put(a,k,v) {
    if(a && a.kind===4 && a.BYTES_PER_ELEMENT)return _ku_packedWrite(a,k,v);
    a[k]=v;
    return v;
}

function _ku_slot(a,k) {return {a:a,k:k,old:_ku_fetch(a,k)};}

function _ku_change(slot,op,v,post) {
    var x=slot.old,n;
    if(op==="+")n=x+v;
    else if(op==="-")n=x-v;
    else if(op==="*")n=x*v;
    else if(op==="/")n=x/v;
    else if(op==="%")n=x%v;
    else if(op==="&")n=x&v;
    else if(op==="|")n=x|v;
    else if(op==="^")n=x^v;
    else if(op===">>")n=x>>v;
    else if(op===">>>")n=x>>>v;
    else n=x<<v;
    _ku_put(slot.a,slot.k,n);
    return post?x:n;
}

function _ku_bufferFill(a,value,start,end) {
    var n=a.length,i=Math.trunc(start||0),stop=end===undefined?n:Math.trunc(end);
    if(i<0)i=Math.max(0,n+i);
    if(stop<0)stop=n+stop;
    if(a.kind===4 && a.BYTES_PER_ELEMENT)return _ku_packedFill(a,value,i,Math.min(n,stop));
    for(;i<stop && i<n;i++)a[i]=value;
    return a;
}

// Build one final string in the same scratch window as _ku_flat.
// Digits are kept least significant first to carry across the decimal point.
function _ku_decimal(value,digits,group) {
    var n=Math.abs(value), places=Math.trunc(Number(digits)||0), d=[], whole=Math.floor(n);
    if(places<0 || places>100)return _ku_fail("RangeError");
    if(!isFinite(n) || n>=1e21)return String(value);
    // Keep binary fractions exact while extracting decimal digits (e.g. 2.55).
    var f=n-whole,i,carry,j=0,parts=[],p,v;
    while(f>0){
        f=f*16777216;
        parts.push(Math.floor(f));
        f=f-Math.floor(f);
    }
    for(i=places-1;i>=0;i--){
        carry=0;
        for(p=parts.length-1;p>=0;p--){
            v=parts[p]*10+carry;
            carry=Math.floor(v/16777216);
            parts[p]=v-carry*16777216;
        }
        d[i]=carry;
    }
    do {d.push(whole%10);whole=Math.floor(whole/10);}while(whole>0);
    carry=parts.length>0 && parts[0]>=8388608;
    for(i=0;carry && i<d.length;i++){
        d[i]=d[i]+1;
        if(d[i]===10)d[i]=0;
        else carry=false;
    }
    if(carry)d.push(1);
    if(value<0){stgWrite(360448+j,45);j++;}
    for(i=d.length-1;i>=0;i--){
        stgWrite(360448+j,48+d[i]);j++;
        if(i===places && places){stgWrite(360448+j,46);j++;}
        if(group && i>places && (i-places)%3===0){stgWrite(360448+j,44);j++;}
    }
    return stringFromBytes(360448,j,1);
}

function _ku_queuePush(q, value) {
    var i=q.length, page=i>>5;
    if((i&31)===0)q.pages.push([]);
    q.pages[page].push(value);
    q.length=i+1;
    return q.length;
}

function _ku_queueRead(q, i) {
    if(i<0 || i>=q.length)return undefined;
    return q.pages[i>>5][i&31];
}

function _ku_imageInfo(image,key) {
    var own=image[key];
    if(own!==undefined)return own;
    if(image.src==="" || image.src===undefined)return key==="complete"?false:0;
    if(key==="complete")return image.width>0 && image.height>0;
    if(key==="naturalWidth")return image.width||0;
    return image.height||0;
}

function _ku_stackPop(q) {
    if(!q.length)return undefined;
    var i=q.length-1,v=q.pages[i>>5].pop();
    if((i&31)===0)q.pages.pop();
    q.length=i;
    return v;
}

function _ku_stackWrite(q,i,v) {
    if(i<0 || i>=8160 || i!==(i>>>0))return runtimeFault(5);
    while(q.length<=i)_ku_queuePush(q,undefined);
    q.pages[i>>5][i&31]=v;
    return v;
}

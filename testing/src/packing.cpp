// Candidate generators only. Python checks the serialized complete layout.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <tuple>
#include <unordered_map>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std;
constexpr double eps = 1e-9;

// Each job specifies a half-open range of eligible poses and a copy count.
// Rows in the output buffer are (pose index, x, y).
struct Job { int first, end, count; };
struct Pose { double w, h; };
struct Placement { double pose, x, y; };
struct Span { double lo, hi; };
struct Profile { int begin, size; };

// At vertical offset d the first conflicting translation along x starts at
// fixed.left - moving.right, the last ends at fixed.right - moving.left.
// Merge across rows conservatively, including any internal cavities.
extern "C" void exclusions(const Span* fixed, int nf, const Span* moving, int nm, Span* out) {
    const double inf = numeric_limits<double>::infinity();
    fill(out, out+nf+nm-1, Span{inf,-inf});
    for (int i=0; i<nf; ++i) {
        if (fixed[i].hi < fixed[i].lo) continue;
        for (int j=0; j<nm; ++j) {
            auto& interval = out[i-j+nm-1];
            interval.lo = min(interval.lo, fixed[i].lo - moving[j].hi);
            interval.hi = max(interval.hi, fixed[i].hi - moving[j].lo);
        }
    }
}

// Each vertical translation keeps a sorted union of free horizontal ranges.
// Updating only the new obstacle lets repeated copies share all prior work.
static void subtract_range(vector<Span>& free, double a, double b) {
    if (a >= b || free.empty() || b <= free.front().lo || a >= free.back().hi) return;
    auto start = lower_bound(free.begin(),free.end(),a,[](Span v,double x){return v.hi <= x;});
    if (start == free.end() || start->lo >= b) return;
    auto end = start;
    while (end != free.end() && end->lo < b) ++end;
    const double l=start->lo, r=(end-1)->hi;
    if (l < a) *start++ = {l,a};
    if (r > b) {
        if (start==end) { free.insert(start,{b,r}); return; }
        *start++ = {b,r};
    }
    free.erase(start,end);
}

static int place_contours(double length, double width, double pitch, double weight,
                        const Pose* poses, const Profile* profiles, const Span* padded,
                        const Span* raw, const Job* jobs, int n, Placement* out, double seconds,
                        int written, const Span* second) {
    const auto stop = Clock::now() + chrono::duration<double>(seconds);
    for (int j=0; j<n; ++j) {
        const auto job=jobs[j];
        vector<vector<vector<Span>>> allowed(job.end-job.first);
        vector<unordered_map<int,vector<Span>>> cache(job.end-job.first);
        for (int i=job.first; i<job.end; ++i) {
            const int rows=1+int(floor((width-poses[i].h+eps)/pitch));
            if (rows>0 && length>=poses[i].w)
                allowed[i-job.first].resize(rows,vector<Span>{{0,length-poses[i].w}});
        }
        auto block_profile = [&](const Placement& placed, const Span* spans, int key) {
            const int fixed=int(placed.pose);
            const auto fp=profiles[fixed];
            for (int i=job.first; i<job.end; ++i) {
                auto& rows=allowed[i-job.first];
                const auto mp=profiles[i];
                auto& ranges=cache[i-job.first][key];
                if (ranges.empty()) {
                    // Two extra rows on the fixed profile cover both margins.
                    ranges.resize(fp.size+mp.size+1);
                    exclusions(spans+fp.begin,fp.size+2,raw+mp.begin+1,mp.size,ranges.data());
                }
                const int base=int(placed.y)-mp.size;
                const int stop_row=min(int(rows.size()),base+int(ranges.size()));
                for (int y=max(0,base); y<stop_row; ++y) {
                    const auto span=ranges[y-base];
                    subtract_range(rows[y],placed.x+span.lo,placed.x+span.hi);
                }
            }
        };
        auto block = [&](const Placement& placed) {
            const int fixed = int(placed.pose);
            block_profile(placed, padded, fixed);
            if (second) block_profile(placed, second, -1-fixed);
        };
        vector<int> order;
        for (int k=0; k<written; ++k) order.push_back(k);
        sort(order.begin(),order.end(),[&](int a,int b){return out[a].x < out[b].x;});
        for (int k : order) {
            if (Clock::now() >= stop) return -1;
            block(out[k]);
        }
        for (int k=0; k<job.count; ++k) {
            if (Clock::now() >= stop) return -1;
            tuple<double,int,int> best;
            Placement pick{-1,0,0};
            for (int i=job.first; i<job.end; ++i) {
                const auto& rows=allowed[i-job.first];
                for (int y=0; y<int(rows.size()); ++y) {
                    if (rows[y].empty()) continue;
                    const double x=rows[y].front().lo;
                    auto rank=make_tuple(x+weight*poses[i].w,y,i);
                    if (pick.pose<0 || rank < best) {
                        best=rank;
                        pick={double(i),x,double(y)};
                    }
                }
            }
            if (pick.pose < 0) return 0;
            out[written++]=pick;
            if (k+1 < job.count) block(pick);
        }
    }
    for (int i=0; i<written; ++i) out[i].y *= pitch;
    return written;
}

extern "C" int contours(double length, double width, double pitch, double weight,
                        const Pose* poses, const Profile* profiles, const Span* padded,
                        const Span* raw, const Job* jobs, int n, Placement* out, double seconds) {
    return place_contours(length, width, pitch, weight, poses, profiles, padded,
                          raw, jobs, n, out, seconds, 0, nullptr);
}
struct Box {
    double x, y, r, t;
    bool contains(const Box& b) const {
        return x <= b.x + eps && y <= b.y + eps && r >= b.r - eps && t >= b.t - eps;
    }
};

// Only newly cut rectangles can become redundant. An unchanged rectangle
// could not have been contained in the larger parent of a new fragment.
static void occupy(vector<Box>& space, Box used) {
    vector<Box> cut;
    size_t n = 0;
    for (Box b : space) {
        if (b.x >= used.r - eps || b.r <= used.x + eps ||
            b.y >= used.t - eps || b.t <= used.y + eps) {
            space[n++] = b;
            continue;
        }
        if (b.x < used.x - eps) cut.push_back({b.x,b.y,used.x,b.t});
        if (b.y < used.y - eps) cut.push_back({b.x,b.y,b.r,used.y});
        if (b.r > used.r + eps) cut.push_back({used.r,b.y,b.r,b.t});
        if (b.t > used.t + eps) cut.push_back({b.x,used.t,b.r,b.t});
    }
    space.resize(n);
    sort(cut.begin(), cut.end(), [](Box a, Box b) {
        return (a.r-a.x)*(a.t-a.y) > (b.r-b.x)*(b.t-b.y);
    });
    for (const auto& c : cut)
        if (none_of(space.begin(), space.end(), [&](Box b){ return b.contains(c); }))
            space.push_back(c);
}

extern "C" int rectangles(double length, double width, double gap, int rule,
                           const Pose* poses, const Job* jobs, int n, Placement* out,
                           double seconds) {
    const auto stop = Clock::now() + chrono::duration<double>(seconds);
    vector<Box> space{{0,0,length+gap,width+gap}};
    int written = 0;
    for (int j=0; j<n; ++j) {
        const auto job = jobs[j];
        for (int k=0; k<job.count; ++k) {
            if (Clock::now() >= stop) return -1;
            tuple<double,double,double,double,int> best;
            int pick = -1;
            Box used{};
            for (const Box& b : space) {
                for (int i=job.first; i<job.end; ++i) {
                    const double r=b.x+poses[i].w+gap, t=b.y+poses[i].h+gap;
                    const double dx=b.r-r, dy=b.t-t;
                    if (min(dx,dy) < -eps) continue;
                    double a=min(dx,dy), s=max(dx,dy);
                    if (rule==1) { a=t; s=b.x; }
                    if (rule==2) { a=r; s=b.y; }
                    if (rule==3) { a=(b.r-b.x)*(b.t-b.y); s=min(dx,dy); }
                    auto rank=make_tuple(a,s,b.x,b.y,i);
                    if (pick < 0 || rank < best) {
                        pick=i;
                        best=rank;
                        used={b.x,b.y,r,t};
                    }
                }
            }
            if (pick < 0) return 0;
            out[written++]={double(pick),used.x,used.y};
            occupy(space,used);
        }
    }
    return written;
}

// A row in this table gives the range of forbidden relative x coordinates
// for a pair of poses. Cache it across different strip layouts for one target.
struct Contacts {
    double pitch, gap;
    const Pose* poses;
    const Profile* profiles;
    const Span* padded;
    const Span* raw;
    int count;
    vector<vector<Span>> table;

    const vector<Span>& get(int a, int b) {
        auto& spans = table[a * count + b];
        if (spans.empty()) {
            const auto f = profiles[a], m = profiles[b];
            spans.resize(f.size + m.size + 1);
            exclusions(padded + f.begin, f.size + 2, raw + m.begin + 1, m.size, spans.data());
            const auto inf = numeric_limits<double>::infinity();
            for (int k=0; k<int(spans.size()); ++k) {
                double y = (k-m.size) * pitch;
                if (y >= poses[a].h + gap || -y >= poses[b].h + gap)
                    spans[k] = {inf, -inf};
            }
        }
        return spans;
    }
};

// For a fixed order and fixed heights, each pair imposes a lower bound
// on x[j] - x[i]. Longest paths give the left-most placement and the
// chain of units responsible for the current strip length.
static double squeeze(vector<Placement>& items, Contacts& contacts, vector<int>& chain) {
    vector<int> parent(items.size(), -1);
    int last = -1;
    double extent = 0;
    for (int i = 0; i < int(items.size()); ++i) {
        auto& p = items[i];
        const int b = int(p.pose);
        p.x = 0;
        for (int j = i-1; j >= 0; --j) {
            const auto q = items[j];
            const int a = int(q.pose);
            if (q.x + contacts.poses[a].w + contacts.gap <= p.x) continue;
            int row = int(p.y - q.y) + contacts.profiles[b].size;
            if (row < 0 || row > contacts.profiles[a].size + contacts.profiles[b].size) continue;
            double x = q.x + contacts.get(a,b)[row].hi;
            if (x > p.x) {
                parent[i] = j;
                p.x = x;
            }
        }
        double end = p.x + contacts.poses[b].w;
        if (end > extent) {
            extent = end;
            last = i;
        }
    }
    chain.clear();
    for (int i = last; i >= 0; i = parent[i]) chain.push_back(i);
    return extent;
}

// How much room is needed from each unit's origin to the right edge?
static vector<double> suffixes(const vector<Placement>& items, Contacts& contacts) {
    vector<double> right(items.size());
    for (int i = int(items.size())-1; i >= 0; --i) {
        const auto p = items[i];
        const int a = int(p.pose);
        right[i] = contacts.poses[a].w;
        for (int j = i+1; j < int(items.size()); ++j) {
            if (right[j] + contacts.poses[a].w + contacts.gap <= right[i]) continue;
            const auto q = items[j];
            const int b = int(q.pose);
            int row = int(q.y - p.y) + contacts.profiles[b].size;
            if (row < 0 || row > contacts.profiles[a].size + contacts.profiles[b].size) continue;
            right[i] = max(right[i], right[j] + contacts.get(a,b)[row].hi);
        }
    }
    return right;
}

// Remove one critical unit. Try to insert it anywhere in the strip. The cost
// of each slot is the longest path through this unit after reinsertion.
static void reinsert(vector<Placement>& items, int index, const Job& job, double width,
                     Contacts& contacts, mt19937& rng) {
    Placement pick = items[index];
    items.erase(items.begin() + index);
    vector<int> unused;
    squeeze(items, contacts, unused);
    const auto right = suffixes(items, contacts);
    const int n = int(items.size());
    vector<double> tail(n+1);
    int slot = index;
    double best = numeric_limits<double>::infinity();
    for (int pose = job.first; pose < job.end; ++pose) {
        const auto size = contacts.poses[pose];
        const int top = int(floor((width - size.h) / contacts.pitch));
        const int height = contacts.profiles[pose].size;
        vector<const Span*> limits(n), reverse_limits(n);
        vector<int> offsets(n), sizes(n);
        for (int j=0; j<n; ++j) {
            const int id = int(items[j].pose);
            const auto& profile = contacts.get(id, pose);
            limits[j] = profile.data();
            // Swapping the fixed and moving profiles reverses the row index.
            // Padding only the fixed one can change the contact slightly.
            reverse_limits[j] = contacts.get(pose, id).data();
            offsets[j] = height - int(items[j].y);
            sizes[j] = int(profile.size());
        }
        auto probe = [&](int y) {
            tail[n] = size.w;
            for (int j=n-1; j>=0; --j) {
                int k = y + offsets[j];
                tail[j] = tail[j+1];
                if (k>=0 && k<sizes[j])
                    tail[j] = max(tail[j], right[j] + reverse_limits[j][sizes[j]-1-k].hi);
            }
            double left = 0;
            for (int j=0; j<=n; ++j) {
                if (left + tail[j] < best) {
                    best = left + tail[j];
                    pick = {double(pose), left, double(y)};
                    slot = j;
                }
                if (j==n || left + size.w >= best) break;
                int k = y + offsets[j];
                if (k>=0 && k<sizes[j])
                    left = max(left, items[j].x + limits[j][k].hi);
            }
        };
        probe(0);
        probe(top);
        if (pick.y <= top) probe(int(pick.y));
        for (int y = 1 + rng()%10; y < top; y += 10) probe(y);
        if (int(pick.pose)==pose) {
            int center = int(pick.y);
            for (int y=max(0, center-10); y<=min(top, center+10); ++y) probe(y);
        }
    }
    items.insert(items.begin() + slot, pick);
}

extern "C" int compact(double length, double width, double pitch, double gap,
                        const Pose* poses, int count, const Profile* profiles,
                        const Span* padded, const Span* raw, const Job* jobs, int n,
                        Placement* out, int attempts, unsigned seed, double seconds,
                        const Span* first, const Span* second, int fillers, int* stats) {
    const auto stop = Clock::now() + chrono::duration<double>(seconds);
    Contacts contacts{pitch, gap, poses, profiles, padded, raw, count,
                      vector<vector<Span>>(size_t(count) * count)};
    vector<Pose> rounded(poses, poses + count);
    for (auto& size : rounded)
        size.h = ceil((size.h + gap) / pitch) * pitch - gap;
    mt19937 rng(seed);
    vector<Job> order(jobs, jobs + n);
    vector<double> priority(count);
    vector<Placement> items;
    vector<pair<double, vector<Placement>>> starts;
    // Rank inexpensive strip starts before trying critical-chain moves.
    for (int trial = 0; trial < attempts * 24; ++trial) {
        double remaining = chrono::duration<double>(stop - Clock::now()).count();
        if (remaining <= 0) return -1;
        for (auto job : order) {
            const auto size = poses[job.first];
            priority[job.first] = size.w * size.h * (trial < 3 ? 1.0 :
                uniform_real_distribution<double>(0.4, 1.6)(rng));
        }
        sort(order.begin(), order.end(), [&](Job a, Job b) {
            return priority[a.first] > priority[b.first];
        });
        const int rules[] = {2, 0, 3, 1};
        double factor = trial % 4 == 0 ? 1.25 : 1.0 + 0.01 * (rng()%12);
        ++stats[0];
        int written = rectangles(factor * length, width, gap, rules[trial % 4], rounded.data(),
                                 order.data(), n, out, remaining);
        if (written <= 0) continue;
        items.assign(out, out + written);
        for (auto& p : items) {
            p.y = min(round(p.y / pitch), floor((width - poses[int(p.pose)].h) / pitch));
        }
        sort(items.begin(), items.end(), [&](Placement a, Placement b) {
            return a.x + poses[int(a.pose)].w / 2 < b.x + poses[int(b.pose)].w / 2;
        });
        vector<int> path;
        double extent = squeeze(items, contacts, path);
        if (any_of(starts.begin(), starts.end(), [&](const auto& old) {
                return abs(old.first-extent)<0.01;
            })) continue;
        starts.emplace_back(extent, items);
        sort(starts.begin(), starts.end(), [](const auto& a, const auto& b){return a.first < b.first;});
        if (int(starts.size())>attempts) starts.pop_back();
        if (!fillers && extent <= length + eps) break;
    }
    for (auto& start : starts) {
        items = move(start.second);
        const int written = int(items.size());
        double shortest = numeric_limits<double>::infinity();
        vector<int> chain;
        int plateau = 0;
        for (int sweep = 0; sweep < 100; ++sweep) {
            if (Clock::now() >= stop) return -1;
            double extent = squeeze(items, contacts, chain);
            if (extent <= length + eps) {
                for (double weight : {0.0, 1.0}) {
                    copy(items.begin(), items.end(), out);
                    double remaining = chrono::duration<double>(stop-Clock::now()).count();
                    ++stats[1];
                    int placed = place_contours(length, width, pitch, weight, poses, profiles,
                                                first, raw, jobs+n, fillers, out, remaining,
                                                written, second);
                    if (placed != 0) {
                        stats[2] = sweep;
                        return placed;
                    }
                }
                break;
            }
            if (extent < shortest-1e-5) {
                shortest = extent;
                plateau = 0;
            }
            if (++plateau > 48 || chain.empty()) break;
            int index = chain[rng() % chain.size()];
            int id = int(items[index].pose);
            for (const auto& job : order) {
                if (id >= job.first && id < job.end) {
                    reinsert(items, index, job, width, contacts, rng);
                    break;
                }
            }
        }
    }
    return 0;
}

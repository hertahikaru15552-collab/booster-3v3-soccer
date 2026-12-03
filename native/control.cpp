#include <algorithm>
#include <cmath>
#include <limits>

namespace {
// Preserve the double-precision normal on nearly collinear paths. A one-ulp
// length difference can change which side is chosen at the first blocked tick.
double norm2(double x, double y) {
    x = std::abs(x);
    y = std::abs(y);
    if (y > x) std::swap(x, y);
    if (y == 0 || !std::isfinite(x)) return x;
    int exponent;
    std::frexp(x, &exponent);
    x = std::ldexp(x, -exponent);
    y = std::ldexp(y, -exponent);
    double xx = x*x, yy = y*y, sum = xx+yy;
    double residual = ((xx-sum)+yy) + std::fma(x,x,-xx) + std::fma(y,y,-yy);
    double root = std::sqrt(sum);
    double correction = (std::fma(-root, root, sum) + residual) / (2*root);
    return std::ldexp(root + correction, exponent);
}

double wrap(double angle) { return std::atan2(std::sin(angle), std::cos(angle)); }

double angular_speed(double error, double limit) {
    if (std::abs(error) <= 1e-6) return 0;
    double speed = std::clamp(2 * error, -limit, limit);
    double floor = std::min(.25, limit);
    if (std::abs(error) >= .15 && std::abs(speed) < floor) return speed > 0 ? floor : -floor;
    return speed;
}
enum WalkMode { Forward, Arrived, ActiveHold, Align, Turn };
}

extern "C" {
// Poses are (field x, field y, heading); out is (body vx, body yaw rate).
int walk_velocity(const double* pose, const double* target, double arrive, double hold,
                  double max_linear, double max_angular, double* out) {
    double dx = target[0]-pose[0], dy = target[1]-pose[1];
    double distance = norm2(dx, dy);
    double final_error = wrap(target[2]-pose[2]);
    out[0] = out[1] = 0;
    if (distance < arrive) {
        if (std::abs(final_error) < .20) {
            if (std::abs(hold) <= 1e-6) return Arrived;
            out[1] = hold;
            return ActiveHold;
        }
        out[1] = angular_speed(final_error, max_angular);
        return Align;
    }
    double error = wrap(std::atan2(dy, dx) - pose[2]);
    out[1] = angular_speed(error, max_angular);
    if (std::abs(error) > .5) return Turn;
    if (distance > 1e-6) {
        double raw = .9 * distance * std::cos(error);
        double floor = std::min(.3, max_linear);
        out[0] = std::abs(raw) < floor ? std::copysign(floor, raw) : std::clamp(raw, -max_linear, max_linear);
    }
    return Forward;
}

// Each obstacle is (x, y, radius). Return the remembered detour side, or zero for a clear path.
int detour(const double* pose, const double* target, const double* obstacles, int count,
           double start_ignore, double target_ignore, double margin, int previous_side, double* via) {
    double dx = target[0]-pose[0], dy = target[1]-pose[1];
    double length = norm2(dx, dy);
    if (length < 1e-6) return 0;
    dx /= length;
    dy /= length;
    double nearest = std::numeric_limits<double>::infinity();
    double offset = 0;
    int side = 0;
    for (int i=0; i<count; ++i) {
        const double* o = obstacles + 3*i;
        double rx = o[0]-pose[0], ry = o[1]-pose[1];
        double along = rx*dx + ry*dy, lateral = -rx*dy + ry*dx;
        if (along <= start_ignore || along >= length-target_ignore ||
            std::abs(lateral) >= o[2]+margin || along >= nearest) continue;
        nearest = along;
        offset = o[2]+margin;
        side = previous_side ? previous_side : (lateral > 0 ? -1 : 1);
    }
    if (!side) return 0;
    via[0] = pose[0] + dx*nearest - dy*side*offset;
    via[1] = pose[1] + dy*nearest + dx*side*offset;
    via[2] = std::atan2(target[1]-via[1], target[0]-via[0]);
    return side;
}

int avoid_yaw(const double* pose, int player, double vx, double yaw, const double* neighbors,
              int count, double min_distance, double horizon, double bias_limit,
              double angular_limit, double* result) {
    double fx = vx*std::cos(pose[2]), fy = vx*std::sin(pose[2]);
    double speed = norm2(fx, fy), speed2 = fx*fx + fy*fy;
    if (speed <= 1e-6 || min_distance <= 0 || horizon <= 0) return 0;
    double bias = 0;
    for (int i=0; i<count; ++i) {
        double x = neighbors[2*i]-pose[0], y = neighbors[2*i+1]-pose[1];
        double distance = norm2(x, y);
        if (distance <= 1e-6) continue;
        double closest = distance;
        if (speed2 > 1e-9) {
            double time = std::clamp((x*fx+y*fy)/speed2, 0., horizon);
            closest = std::min(distance, norm2(x-fx*time, y-fy*time));
        }
        double scale = std::clamp((min_distance-closest)/min_distance, 0., 1.);
        double lateral = x*(-fy/speed) + y*(fx/speed);
        int side = std::abs(lateral)<.05 ? (player%2 == 0 ? 1 : -1) : (lateral>0 ? -1 : 1);
        bias += side*scale*bias_limit;
    }
    if (std::abs(bias) < 1e-6) return 0;
    *result = std::clamp(yaw+bias, -angular_limit, angular_limit);
    return 1;
}

double heading_error(double angle) { return wrap(angle); }
void transform_xy(double x, double y, const double* pose, int to_field, double* out) {
    double c = std::cos(pose[2]), s = std::sin(pose[2]);
    if (to_field) {
        out[0] = pose[0] + x*c - y*s;
        out[1] = pose[1] + x*s + y*c;
    } else {
        x -= pose[0];
        y -= pose[1];
        out[0] = x*c + y*s;
        out[1] = -x*s + y*c;
    }
}

// The first tick beyond exit starts a timer; coming back inside clears it.
int kick_range(int active, double* far_since, double distance, double now,
               double enter, double exit, double exit_delay) {
    if (active && distance > exit) {
        if (std::isnan(*far_since)) *far_since = now;
        if (now - *far_since < exit_delay) return 1;
        *far_since = std::numeric_limits<double>::quiet_NaN();
        return 0;
    }
    *far_since = std::numeric_limits<double>::quiet_NaN();
    return active || distance <= enter;
}
}

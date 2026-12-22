"""Aggregate load penalty and price projection for the smoothed OFO experiment."""

import casadi as ca

from ofo import OFO


class OFOSoft(OFO):
    """Use the squared aggregate-load penalty and retain hard price bounds."""

    def load_penalty(self):
        return 10 * (
            ca.sumsqr(ca.fmin(self.l, 0)) + ca.sumsqr(ca.fmax(self.l - self.l_max, 0))
        )

    def set_projection_constraints(self):
        self.con = self.p + self.alpha_sym * self.w
        self.ubg, self.lbg = self.p_max, self.p_min

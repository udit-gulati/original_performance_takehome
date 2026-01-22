"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

Validate your results using `python tests/submission_tests.py` without modifying
anything in the tests/ folder.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class KernelBuilder:
    def __init__(self, enable_debug=True):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.enable_debug = enable_debug


    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        if not vliw:
            instrs = []
            for engine, slot in slots:
                instrs.append({engine: [slot]})
            return instrs

        instrs = []
        pending = defaultdict(list)
        written = set()
        read = set()

        def flush():
            nonlocal pending, written, read
            if pending:
                instrs.append(dict(pending))
                pending = defaultdict(list)
                written = set()
                read = set()

        def get_addrs(slot, engine):
            w, r = set(), set()
            def exp(a, v):
                if not isinstance(a, int): return set()
                return set(range(a, a + VLEN)) if v else {a}
            op = slot[0]
            v = engine == "valu" or op in ["vload", "vstore", "vbroadcast", "vselect"]
            if op == "const": w.update(exp(slot[1], False))
            elif op == "load": w.update(exp(slot[1], False)); r.update(exp(slot[2], False))
            elif op == "vload": w.update(exp(slot[1], True)); r.update(exp(slot[2], False))
            elif op == "store": r.update(exp(slot[1], False)); r.update(exp(slot[2], False))
            elif op == "vstore": r.update(exp(slot[1], False)); r.update(exp(slot[2], True))
            elif op == "vbroadcast": w.update(exp(slot[1], True)); r.update(exp(slot[2], False))
            elif op in ["select", "vselect"]:
                ve = (op == "vselect")
                w.update(exp(slot[1], ve))
                for i in range(2, len(slot)): r.update(exp(slot[i], ve))
            elif op == "load_offset":
                # slot is (op, dest_vec, addr_vec, offset)
                w.update(exp(slot[1] + slot[3], False))
                r.update(exp(slot[2] + slot[3], False))
            elif op == "multiply_add":
                w.update(exp(slot[1], True))
                r.update(exp(slot[2], True)); r.update(exp(slot[3], True)); r.update(exp(slot[4], True))
            elif op in ["pause", "halt", "comment", "compare", "vcompare", "trace_write"]: pass
            elif engine in ["alu", "valu"]:
                w.update(exp(slot[1], v))
                if len(slot) > 2: r.update(exp(slot[2], v))
                if len(slot) > 3: r.update(exp(slot[3], v))
            return w, r

        for engine, slot in slots:
            if engine == "debug":
                if not self.enable_debug: continue
                flush(); instrs.append({"debug": [slot]}); continue
            if len(pending[engine]) >= SLOT_LIMITS[engine]: flush()
            w, r = get_addrs(slot, engine)
            if (w & written) or (r & written) or (w & read): flush()
            if engine == "flow" and slot[0] not in ["select", "vselect", "add_imm"]:
                flush(); pending[engine].append(slot); flush()
            else:
                pending[engine].append(slot)
                written.update(w); read.update(r)
        flush()
        return instrs


    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name or f"c_{val}")
            self.add("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, round, i):
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            slots.append(("alu", (op1, tmp1, val_hash_addr, self.scratch_const(val1))))
            slots.append(("alu", (op3, tmp2, val_hash_addr, self.scratch_const(val3))))
            slots.append(("alu", (op2, val_hash_addr, tmp1, tmp2)))
            slots.append(("debug", ("compare", val_hash_addr, (round, i, "hash_stage", hi))))

        return slots

    def build_hash_vector(self, val_hash_addr, tmp1, tmp2, round, i, hash_const_vecs):
        """
        Vectorized hash function that processes 8 values in parallel.
        Returns a list of (engine, slot) tuples.
        The greedy packer in build() will handle the cycle packing.
        """
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            # Use pre-allocated constant vectors
            cv1, cv3 = hash_const_vecs[hi]

            # Vector operations: Cycle N gets op1 and op3, Cycle N+1 gets op2
            slots.append(("valu", (op1, tmp1, val_hash_addr, cv1)))
            slots.append(("valu", (op3, tmp2, val_hash_addr, cv3)))
            slots.append(("valu", (op2, val_hash_addr, tmp1, tmp2)))

            # Debug for each lane (only if enabled)
            if self.enable_debug:
                for vi in range(VLEN):
                    slots.append(("debug", ("compare", val_hash_addr + vi, (round, i + vi, "hash_stage", hi))))

        return slots


    def build_kernel(self, forest_height: int, n_nodes: int, batch_size: int, rounds: int):
        # Scalar pointers and setup
        tmp1 = self.alloc_scratch("init_tmp1")
        init_vars = ["rounds", "n_nodes", "batch_size", "forest_height", "forest_values_p", "inp_indices_p", "inp_values_p"]
        for v in init_vars: self.alloc_scratch(v, 1)
        for idx, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, idx))
            self.add("load", ("load", self.scratch[v], tmp1))

        self.add("flow", ("pause",))
        if self.enable_debug: self.add("debug", ("comment", "Optimized Kernel Start"))

        # Pre-calculate batch chunk memory addresses
        ptr_idx = {}; ptr_val = {}
        for i in range(0, batch_size, VLEN):
            ic = self.scratch_const(i, f"const_{i}")
            pi = self.alloc_scratch(f"ptr_idx_{i}"); pv = self.alloc_scratch(f"ptr_val_{i}")
            self.add("alu", ("+", pi, self.scratch["inp_indices_p"], ic))
            self.add("alu", ("+", pv, self.scratch["inp_values_p"], ic))
            ptr_idx[i] = pi; ptr_val[i] = pv

        # Vector scratch registers
        v_idx = self.alloc_scratch("idx", VLEN); v_val = self.alloc_scratch("val", VLEN)
        v_nv = self.alloc_scratch("nv", VLEN); v_ai = self.alloc_scratch("abs_idx", VLEN)
        v_t1 = self.alloc_scratch("t1", VLEN); v_t2 = self.alloc_scratch("t2", VLEN); v_t3 = self.alloc_scratch("t3", VLEN)
        
        # Vectorized constants
        v_zero = self.alloc_scratch("v_zero", VLEN); v_one = self.alloc_scratch("v_one", VLEN)
        v_two = self.alloc_scratch("v_two", VLEN); v_nn = self.alloc_scratch("v_nn", VLEN)
        v_fp = self.alloc_scratch("v_fp", VLEN)
        
        self.add("valu", ("vbroadcast", v_zero, self.scratch_const(0)))
        self.add("valu", ("vbroadcast", v_one, self.scratch_const(1)))
        self.add("valu", ("vbroadcast", v_two, self.scratch_const(2)))
        self.add("valu", ("vbroadcast", v_nn, self.scratch["n_nodes"]))
        self.add("valu", ("vbroadcast", v_fp, self.scratch["forest_values_p"]))

        h_consts = []
        for hi, (_, val1, _, _, val3) in enumerate(HASH_STAGES):
            cv1 = self.alloc_scratch(f"hc1_{hi}", VLEN); cv3 = self.alloc_scratch(f"hc3_{hi}", VLEN)
            self.add("valu", ("vbroadcast", cv1, self.scratch_const(val1)))
            self.add("valu", ("vbroadcast", cv3, self.scratch_const(val3)))
            h_consts.append((cv1, cv3))

        body = []
        for round in range(rounds):
            for i in range(0, batch_size, VLEN):
                pi = ptr_idx[i]; pv = ptr_val[i]
                
                # Fetch indices and values
                body.append(("load", ("vload", v_idx, pi)))
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_idx+vi, (round, i+vi, "idx"))))
                
                body.append(("load", ("vload", v_val, pv)))
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_val+vi, (round, i+vi, "val"))))

                # Irregular load: node_val[vi] = mem[forest_values_p + idx[vi]]
                body.append(("valu", ("+", v_ai, v_idx, v_fp)))
                for vi in range(VLEN):
                    body.append(("load", ("load_offset", v_nv, v_ai, vi)))
                
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_nv+vi, (round, i+vi, "node_val"))))

                # Hash stage
                body.append(("valu", ("^", v_val, v_val, v_nv)))
                body.extend(self.build_hash_vector(v_val, v_t1, v_t2, round, i, h_consts))
                
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_val+vi, (round, i+vi, "hashed_val"))))

                # New indices: 2*idx + (2 - (val % 2 == 0))
                body.append(("valu", ("%", v_t1, v_val, v_two)))
                body.append(("valu", ("==", v_t1, v_t1, v_zero)))
                body.append(("valu", ("-", v_t3, v_two, v_t1)))
                body.append(("valu", ("*", v_idx, v_idx, v_two)))
                body.append(("valu", ("+", v_idx, v_idx, v_t3)))
                
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_idx+vi, (round, i+vi, "next_idx"))))

                # Wrap-around: idx = (idx < n_nodes) * idx
                body.append(("valu", ("<", v_t1, v_idx, v_nn)))
                body.append(("valu", ("*", v_idx, v_t1, v_idx)))
                
                if self.enable_debug:
                    for vi in range(VLEN): body.append(("debug", ("compare", v_idx+vi, (round, i+vi, "wrapped_idx"))))

                # Store back
                body.append(("store", ("vstore", pi, v_idx)))
                body.append(("store", ("vstore", pv, v_val)))

        self.instrs.extend(self.build(body, vliw=True))
        self.instrs.append({"flow": [("pause",)]})


BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)
    # print(kb.instrs)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        # Full-scale example for performance testing
        do_kernel_test(10, 16, 256, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()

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
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # Simple slot packing that just uses one slot per instruction bundle
        instrs = []
        for engine, slot in slots:
            instrs.append({engine: [slot]})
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
            addr = self.alloc_scratch(name)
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
        """Vectorized hash function that processes 8 values in parallel"""
        slots = []

        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            # Use pre-allocated constant vectors
            const1_vec = hash_const_vecs[hi][0]
            const3_vec = hash_const_vecs[hi][1]

            # Vector operations
            slots.append(("valu", (op1, tmp1, val_hash_addr, const1_vec)))
            slots.append(("valu", (op3, tmp2, val_hash_addr, const3_vec)))
            slots.append(("valu", (op2, val_hash_addr, tmp1, tmp2)))

            # Debug for each lane
            for vi in range(VLEN):
                slots.append(("debug", ("compare", val_hash_addr + vi, (round, i + vi, "hash_stage", hi))))

        return slots


    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        """
        Vectorized implementation using SIMD operations.
        Processes VLEN (8) items at a time using vector instructions.
        """
        tmp1 = self.alloc_scratch("tmp1")
        tmp2 = self.alloc_scratch("tmp2")
        tmp3 = self.alloc_scratch("tmp3")

        # Scratch space addresses
        init_vars = [
            "rounds",
            "n_nodes",
            "batch_size",
            "forest_height",
            "forest_values_p",
            "inp_indices_p",
            "inp_values_p",
        ]
        for v in init_vars:
            self.alloc_scratch(v, 1)
        for i, v in enumerate(init_vars):
            self.add("load", ("const", tmp1, i))
            self.add("load", ("load", self.scratch[v], tmp1))

        zero_const = self.scratch_const(0)
        one_const = self.scratch_const(1)
        two_const = self.scratch_const(2)

        # Pause instructions are matched up with yield statements in the reference
        # kernel to let you debug at intermediate steps. The testing harness in this
        # file requires these match up to the reference kernel's yields, but the
        # submission harness ignores them.
        self.add("flow", ("pause",))
        # Any debug engine instruction is ignored by the submission simulator
        self.add("debug", ("comment", "Starting loop"))

        body = []  # array of slots

        # Vector scratch registers (8 words each)
        vec_idx = self.alloc_scratch("vec_idx", VLEN)
        vec_val = self.alloc_scratch("vec_val", VLEN)
        vec_node_val = self.alloc_scratch("vec_node_val", VLEN)
        vec_tmp1 = self.alloc_scratch("vec_tmp1", VLEN)
        vec_tmp2 = self.alloc_scratch("vec_tmp2", VLEN)
        vec_tmp3 = self.alloc_scratch("vec_tmp3", VLEN)

        # Broadcast constants to vectors
        vec_zero = self.alloc_scratch("vec_zero", VLEN)
        vec_one = self.alloc_scratch("vec_one", VLEN)
        vec_two = self.alloc_scratch("vec_two", VLEN)
        vec_n_nodes = self.alloc_scratch("vec_n_nodes", VLEN)

        body.append(("valu", ("vbroadcast", vec_zero, zero_const)))
        body.append(("valu", ("vbroadcast", vec_one, one_const)))
        body.append(("valu", ("vbroadcast", vec_two, two_const)))
        body.append(("valu", ("vbroadcast", vec_n_nodes, self.scratch["n_nodes"])))

        # Pre-allocate hash constant vectors
        hash_const_vecs = []
        for hi, (op1, val1, op2, op3, val3) in enumerate(HASH_STAGES):
            const1_vec = self.alloc_scratch(f"hash_const1_vec_{hi}", VLEN)
            const3_vec = self.alloc_scratch(f"hash_const3_vec_{hi}", VLEN)
            body.append(("valu", ("vbroadcast", const1_vec, self.scratch_const(val1))))
            body.append(("valu", ("vbroadcast", const3_vec, self.scratch_const(val3))))
            hash_const_vecs.append((const1_vec, const3_vec))

        # Scalar temporaries for address calculation and node value loads

        tmp_addr = self.alloc_scratch("tmp_addr")
        tmp_idx_scalar = self.alloc_scratch("tmp_idx_scalar")
        tmp_node_val_scalar = self.alloc_scratch("tmp_node_val_scalar")

        for round in range(rounds):
            # Process batch in chunks of VLEN (8)
            for i in range(0, batch_size, VLEN):
                i_const = self.scratch_const(i)

                # Vector load: idx_vec = mem[inp_indices_p + i : inp_indices_p + i + VLEN]
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("load", ("vload", vec_idx, tmp_addr)))
                for vi in range(VLEN):
                    body.append(("debug", ("compare", vec_idx + vi, (round, i + vi, "idx"))))

                # Vector load: val_vec = mem[inp_values_p + i : inp_values_p + i + VLEN]
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("load", ("vload", vec_val, tmp_addr)))
                for vi in range(VLEN):
                    body.append(("debug", ("compare", vec_val + vi, (round, i + vi, "val"))))

                # Load node values - irregular memory access, need scalar loads
                # node_val_vec[vi] = mem[forest_values_p + idx_vec[vi]] for each vi
                for vi in range(VLEN):
                    # tmp_idx_scalar = idx_vec[vi]
                    body.append(("alu", ("+", tmp_addr, self.scratch["forest_values_p"], vec_idx + vi)))
                    body.append(("load", ("load", vec_node_val + vi, tmp_addr)))
                    body.append(("debug", ("compare", vec_node_val + vi, (round, i + vi, "node_val"))))

                # val_vec = val_vec ^ node_val_vec
                body.append(("valu", ("^", vec_val, vec_val, vec_node_val)))

                # val_vec = myhash(val_vec) - vectorized hash
                body.extend(self.build_hash_vector(vec_val, vec_tmp1, vec_tmp2, round, i, hash_const_vecs))
                for vi in range(VLEN):
                    body.append(("debug", ("compare", vec_val + vi, (round, i + vi, "hashed_val"))))

                # idx_vec = 2*idx_vec + (1 if val_vec % 2 == 0 else 2)
                # tmp1 = val_vec % 2
                body.append(("valu", ("%", vec_tmp1, vec_val, vec_two)))
                # tmp1 = (tmp1 == 0)
                body.append(("valu", ("==", vec_tmp1, vec_tmp1, vec_zero)))
                # tmp3 = select(tmp1, 1, 2)
                body.append(("flow", ("vselect", vec_tmp3, vec_tmp1, vec_one, vec_two)))
                # idx_vec = idx_vec * 2
                body.append(("valu", ("*", vec_idx, vec_idx, vec_two)))
                # idx_vec = idx_vec + tmp3
                body.append(("valu", ("+", vec_idx, vec_idx, vec_tmp3)))
                for vi in range(VLEN):
                    body.append(("debug", ("compare", vec_idx + vi, (round, i + vi, "next_idx"))))

                # idx_vec = 0 if idx_vec >= n_nodes else idx_vec
                # tmp1 = (idx_vec < n_nodes)
                body.append(("valu", ("<", vec_tmp1, vec_idx, vec_n_nodes)))
                # idx_vec = select(tmp1, idx_vec, 0)
                body.append(("flow", ("vselect", vec_idx, vec_tmp1, vec_idx, vec_zero)))
                for vi in range(VLEN):
                    body.append(("debug", ("compare", vec_idx + vi, (round, i + vi, "wrapped_idx"))))

                # Vector store: mem[inp_indices_p + i : inp_indices_p + i + VLEN] = idx_vec
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_indices_p"], i_const)))
                body.append(("store", ("vstore", tmp_addr, vec_idx)))

                # Vector store: mem[inp_values_p + i : inp_values_p + i + VLEN] = val_vec
                body.append(("alu", ("+", tmp_addr, self.scratch["inp_values_p"], i_const)))
                body.append(("store", ("vstore", tmp_addr, vec_val)))

        body_instrs = self.build(body)
        self.instrs.extend(body_instrs)
        # Required to match with the yield in reference_kernel2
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

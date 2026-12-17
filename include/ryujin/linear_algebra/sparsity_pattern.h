//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Copyright (C) 2026 by the ryujin authors
//

#pragma once

#include <ryujin/base/compile_time_options.h>
#include <ryujin/base/convenience_macros.h>
#include <ryujin/base/gpu.h>

#include <deal.II/base/aligned_vector.h>
#include <deal.II/base/config.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/partitioner.h>

#include <ostream>
#include <span>
#include <vector>

namespace ryujin
{
  /**
   * Integer type for offsets into the data arrays of sparse matrices. The
   * offsets range up to the number of nonzero entries times the number of
   * components per MPI rank, which exceeds 2^32 for large problems.
   */
#ifdef WITH_64BIT_OFFSETS
  using offset_type = std::size_t;
#else
  using offset_type = unsigned int;
#endif

  /**
   * The shape of a SparsityPattern.
   *
   * @ingroup LinearAlgebra
   */
  enum class PatternShape {
    /**
     * Rows and columns are indexed by the same partitioner. Every row has
     * a diagonal entry that is stored first, and the position of the
     * transposed entry is available for every entry.
     */
    square,

    /**
     * Rows and columns are indexed by two different partitioners.
     */
    rectangular
  };

  template <int warp_size,
            typename MemorySpace = dealii::MemorySpace::Host,
            PatternShape shape = PatternShape::square>
  class SparsityPatternView;


  /**
   * A sparsity pattern in global numbering that stores the column indices
   * of a set of rows, typically the locally relevant rows of an MPI rank.
   *
   * In contrast to dealii::DynamicSparsityPattern, different rows can be
   * filled concurrently.
   *
   * @ingroup LinearAlgebra
   */
  class DynamicSparsityPattern
  {
  public:
    using size_type = dealii::types::global_dof_index;

    /**
     * Reinitialize the pattern with empty rows for all indices of @p rows.
     */
    void reinit(const dealii::IndexSet &rows);

    /**
     * Append the column indices [@p begin, @p end) to a @p row. Rows that
     * are not stored are ignored. Different rows can be filled
     * concurrently.
     */
    template <typename Iterator>
    void
    add_entries(const size_type row, const Iterator begin, const Iterator end)
    {
      const auto i = rows_.index_within_set(row);
      if (i != dealii::numbers::invalid_dof_index)
        columns_[i].insert(columns_[i].end(), begin, end);
    }

    /**
     * Append the column index @p column to a @p row. Rows that are not
     * stored are ignored.
     */
    void add(const size_type row, const size_type column)
    {
      add_entries(row, &column, &column + 1);
    }

    /**
     * Sort the column indices of all rows and remove duplicates.
     */
    void compress();

    /**
     * Print all stored rows in the format of
     * dealii::DynamicSparsityPattern::print(): [row,column,column,...]
     */
    void print(std::ostream &out) const;

    /**
     * Send all rows that are not in @p locally_owned to their owner and
     * add them there. The rows are kept on the sending rank. This is
     * SparsityTools::distribute_sparsity_pattern() for a
     * DynamicSparsityPattern.
     */
    void distribute(const dealii::IndexSet &locally_owned,
                    const MPI_Comm communicator);

    /**
     * Return the set of stored rows.
     */
    const dealii::IndexSet &row_index_set() const
    {
      return rows_;
    }

    /**
     * Return the column indices of a @p row, or an empty range if the row
     * is not stored.
     */
    std::span<const size_type> columns(const size_type row) const
    {
      const auto i = rows_.index_within_set(row);
      if (i == dealii::numbers::invalid_dof_index)
        return {};
      return columns_[i];
    }

    /**
     * Return the number of column indices of a @p row.
     */
    unsigned int row_length(const size_type row) const
    {
      return columns(row).size();
    }

  private:
    dealii::IndexSet rows_;
    std::vector<std::vector<size_type>> columns_;
  };


  /**
   * A specialized sparsity pattern for efficient, vectorized SIMD and GPU
   * access.
   *
   * In the vectorized row index region [0, n_internal_dofs) we store data
   * as an array-of-struct-of-array type as follows:
   *
   *  - At the innermost 'array' level, we group data from warp_size rows
   *    (a "warp") contiguously in memory, using a given column block as
   *    determined by the sparsity pattern.
   *
   *  - Next come the different components in case we have a
   *    multi-component matrix, i.e., the 'struct' level groups the
   *    components next to the inner array of row data.
   *
   *  - Finally, the outer array aligns the different components in a CSR
   *    format, i.e., row-by-row (or row-chunk-per-row-chunk) and along
   *    columns, following the sparsity pattern.
   *
   * For the non-vectorized row index region [n_internal_dofs,
   * n_locally_relevant_dofs) we store the matrix in CSR format (equivalent
   * to the static dealii::SparsityPattern).
   *
   * The pattern is distributed by rows: a row is owned by the MPI rank
   * that owns its index in the row partitioner. A ghost row has to hold a
   * subset of the entries of the same row on the owning rank.
   *
   * The template parameter @p shape selects between a PatternShape::square
   * pattern, whose rows and columns are indexed by the same partitioner,
   * and a PatternShape::rectangular pattern with a separate partitioner
   * for the columns.
   *
   * @ingroup LinearAlgebra
   */
  template <int warp_size, PatternShape shape = PatternShape::square>
  class SparsityPattern
      : public MirroredResidency<SparsityPattern<warp_size, shape>>
  {
  public:
    /**
     * @name Types
     */
    //@{

    /**
     * A structure describing a single matrix entry (given by a row index
     * and an index for the column within that row) that has to be sent to
     * a neighboring MPI rank during an update_ghost_rows(), or compress()
     * operation.
     */
    struct ExchangeDescription {
      unsigned int row;
      unsigned int column_index;
    };

    /**
     * A shared pointer to an MPI partitioner.
     */
    using Partitioner =
        std::shared_ptr<const dealii::Utilities::MPI::Partitioner>;

    //@}
    /**
     * @name Constructor and initialization
     */
    //@{

    /**
     * Default constructor.
     */
    SparsityPattern();

    /**
     * Constructor taking a sparsity pattern template, an MPI partitioner
     * and the number of (regular) internal dofs as an argument. The
     * constructor calls SparsityPattern::reinit() internally.
     */
    SparsityPattern(const unsigned int n_internal_dofs,
                    const DynamicSparsityPattern &pattern,
                    const Partitioner &partitioner,
                    bool symmetrize_ghost_range = true,
                    const TransferPolicy transfer_policy =
                        TransferPolicy::explicit_transfers)
      requires(shape == PatternShape::square);

    /**
     * Reinit function that reinitializes the SIMD sparsity pattern for a
     * given sparsity pattern template, an MPI partitioner and the number
     * of (regular) internal dofs.
     *
     * @note If the @p symmetrize_ghost_range parameter is set to true,
     * then all transpose entries (j, i) are added to the sparsity pattern,
     * where i is within the locally owned range. This access is required
     * for our stencil based methods.
     */
    void reinit(const unsigned int n_internal_dofs,
                const DynamicSparsityPattern &pattern,
                const Partitioner &partitioner,
                bool symmetrize_ghost_range = true,
                const TransferPolicy transfer_policy =
                    TransferPolicy::explicit_transfers)
      requires(shape == PatternShape::square);

    /**
     * Reinit function that reinitializes a rectangular SIMD sparsity
     * pattern for a given sparsity pattern template, an MPI partitioner
     * for the rows, an MPI partitioner for the columns, and the number of
     * (regular) internal rows.
     *
     * @note All column indices of a row stored in @p pattern have to be
     * locally relevant for the @p column_partitioner.
     */
    void reinit(const unsigned int n_internal_dofs,
                const DynamicSparsityPattern &pattern,
                const Partitioner &row_partitioner,
                const Partitioner &column_partitioner,
                const TransferPolicy transfer_policy =
                    TransferPolicy::explicit_transfers)
      requires(shape == PatternShape::rectangular);

    /**
     * Return a (read only) view on the sparsity pattern for the selected
     * memory space.
     */
    template <typename MemorySpace = dealii::MemorySpace::Host>
    SparsityPatternView<warp_size, MemorySpace, shape> view() const;

    /**
     * Return the partitioner of the rows and columns of a square pattern.
     */
    const Partitioner &partitioner() const
      requires(shape == PatternShape::square)
    {
      return row_partitioner_;
    }

    /**
     * Return the partitioner of the rows.
     */
    ACCESSOR_READ_ONLY_NO_DEREFERENCE(row_partitioner);

    /**
     * Return the partitioner of the columns.
     */
    ACCESSOR_READ_ONLY_NO_DEREFERENCE(column_partitioner);

    /**
     * An array of ExchangeDescription structures listing all (locally
     * owned) entries, potentially duplicated, and arranged consecutively
     * by send targets. The function returns a reference to a Mirrored
     * object holding {row, column_index} pairs that can be accessed on
     * both memory spaces.
     */
    ACCESSOR_READ_ONLY(entries_to_be_sent);

    /**
     * All send targets stored as a pair consisting of an MPI rank (first
     * entry) and a corresponding index range into entries_to_be_sent given
     * by the half open range [send_targets[p-1].second, send_targets[p])
     */
    ACCESSOR_READ_ONLY(send_targets);

    /**
     * All receive targets are stored as a pair consisting of an MPI rank
     * (first entry) and a corresponding index range into the (serial)
     * data array given by the half open range
     * [receive_targets[p-1].second, receive_targets[p].second).
     *
     * Note, that indices into the data array start with the "locally
     * relevant", or "ghost range" offset by n_locally_owned_dofs and
     * multiplied by the number of components stored by the (vector valued)
     * matrix.
     */
    ACCESSOR_READ_ONLY(receive_targets);

  private:
    //@}
    /**
     * @name Internal fields, methods, and friends
     */
    //@{

    Partitioner row_partitioner_;
    Partitioner column_partitioner_;

    unsigned int n_internal_dofs_;
    unsigned int n_locally_owned_dofs_;

    mutable MirroredBuffer<unsigned int *> row_starts_{
        "sparsity_pattern_row_starts"};
    mutable MirroredBuffer<unsigned int *> column_indices_{
        "sparsity_pattern_column_indices"};
    mutable MirroredBuffer<unsigned int *> indices_transposed_{
        "sparsity_pattern_indices_transposed"};

    Mirrored<ExchangeDescription *> entries_to_be_sent_{
        "sparsity_pattern_entries_to_be_sent"};

    std::vector<std::pair<unsigned int, unsigned int>> send_targets_;
    std::vector<std::pair<unsigned int, unsigned int>> receive_targets_;

    /*
     * The common implementation of the reinit() functions:
     */

    void reinit_internal(const unsigned int n_internal_dofs,
                         const DynamicSparsityPattern &pattern,
                         const Partitioner &row_partitioner,
                         const Partitioner &column_partitioner,
                         const bool symmetrize_ghost_range,
                         const TransferPolicy transfer_policy);

    /*
     * Storage primitives used by the MirroredResidency base class:
     */

    template <typename MemorySpace>
    void allocate_storage() const;

    template <typename To, typename From>
    void deep_copy_storage() const;

    template <typename MemorySpace>
    void deallocate_storage();


    friend class MirroredResidency<SparsityPattern<warp_size, shape>>;

    template <int, typename, PatternShape>
    friend class SparsityPatternView;
    //@}
  };


  /**
   * This class models a "view" of the sparsity pattern that lives in the
   * host or device memory space. It provides a number of methods for
   * iterating over the sparsity pattern and offset computation.
   *
   * @note This class is designed to be captured by value in computation
   * loops with access to either the host or device memory space. As such
   * we do not store a reference to the underlying SparsityPattern but
   * rather raw pointers into the corresponding memory. The view is only
   * valid as long as the underlying SparsityPattern object is not
   * modified.
   *
   * @ingroup LinearAlgebra
   */
  template <int warp_size, typename MemorySpace, PatternShape shape>
  class SparsityPatternView
  {
  public:
    /**
     * @name Constructor and initialization
     */
    //@{

    SparsityPatternView() = default;

    SparsityPatternView(
        const SparsityPattern<warp_size, shape> &sparsity_pattern);

    void reinit(const SparsityPattern<warp_size, shape> &sparsity_pattern);

    //@}
    /**
     * @name General information about the sparsity pattern
     */
    //@{

    /**
     * The number of locally internal rows of the sparsity pattern that are
     * stored in optimized "array-of-struct-of-array" format.
     */
    DEAL_II_HOST_DEVICE
    unsigned int n_internal_dofs() const;

    /**
     * The number of locally owned rows of the sparsity pattern.
     */
    DEAL_II_HOST_DEVICE
    unsigned int n_locally_owned_dofs() const;

    /**
     * The total number of rows of the given sparsity pattern. This number
     * comprises all locally owned rows and the ghost row range and is
     * equal to n_locally_relevant.
     */
    DEAL_II_HOST_DEVICE
    unsigned int n_rows() const;

    /**
     * The total number of nonzero elements of the given sparsity pattern.
     */
    DEAL_II_HOST_DEVICE
    unsigned int n_nonzero_elements() const;

    //@}
    /**
     * @name Properties of a row
     */
    //@{

    /**
     * Return the "stride size" of a given row index, i.e., the distance in
     * memory between two consecutive column entries of the row. The
     * function returns warp_size for all indices in the range [0,
     * n_internal_dofs) and 1 otherwise.
     */
    DEAL_II_HOST_DEVICE
    unsigned int stride_of_row(const unsigned int row) const;

    /**
     * Return a pointer to the array of column indices for the given row,
     * i.e., for a given row index i:
     * ```
     * const unsigned int *js = sparsity_pattern.columns(i);
     * ```
     * is a pointer to the column index j (or column indices *js when SIMD
     * vectorized).
     */
    DEAL_II_HOST_DEVICE
    const unsigned int *columns(const unsigned int row) const;

    /**
     * Return the row length of a given row index.
     */
    DEAL_II_HOST_DEVICE
    unsigned int row_length(const unsigned int row) const;

    /**
     * Given a row index @p row and a column index @p column return the
     * corresponding column index, i.e., the position of the column in the
     * stencil of nonzero row entries.
     */
    DEAL_II_HOST_DEVICE
    unsigned int column_index(const unsigned int row,
                              const unsigned int column) const;

    //@}
    /**
     * @name Offset calculation
     */
    //@{

    /**
     * Given a row index, an index for the column (within [0,
     * row_length(row)), and a component index return the position of the
     * matrix entry in the data array.
     */
    template <unsigned int n_components = 1>
    DEAL_II_HOST_DEVICE offset_type
    offset(const unsigned int row,
           const unsigned int column_index,
           const unsigned int component = 0) const;

    /**
     * Specialized version of the function above that computes the offset
     * only for the internal part and pointing to component 0. This variant
     * avoids a number of index computations and an if statement.
     *
     * @note The stride between two components of the returned offset is
     * warp_size. Furthermore, the matrix entries of the rows row, row + 1,
     * ..., row + k of the same warp are stored consecutively starting at
     * the returned offset.
     *
     * @pre row must be within the internal index range.
     */
    template <unsigned int n_components = 1>
    DEAL_II_HOST_DEVICE offset_type offset_internal(
        const unsigned int row, const unsigned int column_index) const;

    /**
     * Given a row index, an index for the column (within [0,
     * row_length(row)), and a component index return the position of the
     * *transposed* matrix entry in the data array.
     */
    template <unsigned int n_components = 1>
    DEAL_II_HOST_DEVICE offset_type
    transposed_offset(const unsigned int row,
                      const unsigned int column_index,
                      const unsigned int component = 0) const
      requires(shape == PatternShape::square);

    /**
     * Specialized version of the function above that computes the offset
     * only for the internal part and pointing to component 0. This variant
     * avoids a number of index computations and an if statement.
     *
     * @pre row must be within the internal index range.
     */
    template <unsigned int n_components = 1>
    DEAL_II_HOST_DEVICE const unsigned int *
    transposed_offset_internal(const unsigned int row,
                               const unsigned int column_index) const
      requires(shape == PatternShape::square);

    /**
     * Return an offset pointing to the first element of the ghost range,
     * i.e., the value corresponding to
     * `offset(sparsity_->n_locally_owned_dofs(), 0, 0)`.
     *
     * @note If the sparsity pattern does not contain a ghost range, then
     * the offset points one element past the data array of the sparse
     * matrix.
     */
    template <unsigned int n_components = 1>
    DEAL_II_HOST_DEVICE offset_type ghost_offset() const;

    //@}
    /**
     * @name Internal fields, methods, and friends
     */
    //@{

  private:
    unsigned int n_internal_dofs_;
    unsigned int n_locally_owned_dofs_;

    unsigned int n_row_starts_;
    const unsigned int *row_starts_;
    const unsigned int *column_indices_;
    const unsigned int *indices_transposed_;
    //@}
  };


#ifndef DOXYGEN
  /*
   * -------------------------------------------------------------------------
   * Inline function definitions
   * -------------------------------------------------------------------------
   */


  template <int warp_size, PatternShape shape>
  template <typename MemorySpace>
  SparsityPatternView<warp_size, MemorySpace, shape>
  SparsityPattern<warp_size, shape>::view() const
  {
    this->template prepare_read_access<MemorySpace>();

    return SparsityPatternView<warp_size, MemorySpace, shape>(*this);
  }


  template <int warp_size, PatternShape shape>
  template <typename MemorySpace>
  void SparsityPattern<warp_size, shape>::allocate_storage() const
  {
    row_starts_.template allocate<MemorySpace>();
    column_indices_.template allocate<MemorySpace>();
    if constexpr (shape == PatternShape::square)
      indices_transposed_.template allocate<MemorySpace>();
  }


  template <int warp_size, PatternShape shape>
  template <typename To, typename From>
  void SparsityPattern<warp_size, shape>::deep_copy_storage() const
  {
    row_starts_.template deep_copy<To, From>();
    column_indices_.template deep_copy<To, From>();
    if constexpr (shape == PatternShape::square)
      indices_transposed_.template deep_copy<To, From>();
  }


  template <int warp_size, PatternShape shape>
  template <typename MemorySpace>
  void SparsityPattern<warp_size, shape>::deallocate_storage()
  {
    row_starts_.template deallocate<MemorySpace>();
    column_indices_.template deallocate<MemorySpace>();
    if constexpr (shape == PatternShape::square)
      indices_transposed_.template deallocate<MemorySpace>();
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  SparsityPatternView<warp_size, MemorySpace, shape>::SparsityPatternView(
      const SparsityPattern<warp_size, shape> &sparsity_pattern)
  {
    reinit(sparsity_pattern);
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  void SparsityPatternView<warp_size, MemorySpace, shape>::reinit(
      const SparsityPattern<warp_size, shape> &sparsity_pattern)
  {
    n_internal_dofs_ = sparsity_pattern.n_internal_dofs_;
    n_locally_owned_dofs_ = sparsity_pattern.n_locally_owned_dofs_;

    n_row_starts_ = sparsity_pattern.row_starts_.size();
    row_starts_ = sparsity_pattern.row_starts_.template data<MemorySpace>();
    column_indices_ =
        sparsity_pattern.column_indices_.template data<MemorySpace>();
    indices_transposed_ = nullptr;
    if constexpr (shape == PatternShape::square)
      indices_transposed_ =
          sparsity_pattern.indices_transposed_.template data<MemorySpace>();
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::n_internal_dofs() const
  {
    return n_internal_dofs_;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::n_locally_owned_dofs()
      const
  {
    return n_locally_owned_dofs_;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::n_rows() const
  {
    Assert(n_row_starts_ > 0, dealii::ExcNotInitialized());

    return n_row_starts_ - 1;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::n_nonzero_elements() const
  {
    Assert(n_row_starts_ > 0, dealii::ExcNotInitialized());

    return row_starts_[n_row_starts_ - 1];
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::stride_of_row(
      const unsigned int row) const
  {
    AssertIndexRange(row, n_rows());

    if (row < n_internal_dofs_)
      return warp_size;
    else
      return 1;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE const unsigned int *
  SparsityPatternView<warp_size, MemorySpace, shape>::columns(
      const unsigned int row) const
  {
    AssertIndexRange(row, n_rows());

    if (row < n_internal_dofs_)
      return column_indices_ + row_starts_[row / warp_size] + row % warp_size;
    else
      return column_indices_ + row_starts_[row];
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::row_length(
      const unsigned int row) const
  {
    AssertIndexRange(row, n_rows());

    if (row < n_internal_dofs_) {
      const unsigned int warp = row / warp_size;
      return (row_starts_[warp + 1] - row_starts_[warp]) / warp_size;
    } else {
      return row_starts_[row + 1] - row_starts_[row];
    }
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE unsigned int
  SparsityPatternView<warp_size, MemorySpace, shape>::column_index(
      const unsigned int row, const unsigned int column) const
  {
    const auto &row_length = this->row_length(row);
    const auto &stride_size = this->stride_of_row(row);

    // FIXME: with C++23 use std::views::stride and binary search instead...

    const unsigned int *js = columns(row);
    for (unsigned int k = 0; k < row_length; ++k)
      if (js[k * stride_size] == column)
        return k;

    Assert(false, dealii::ExcMessage("Column index not found in given row"));
    return -1;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  template <unsigned int n_components>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE offset_type
  SparsityPatternView<warp_size, MemorySpace, shape>::offset(
      const unsigned int row,
      const unsigned int column_index,
      const unsigned int comp) const
  {
    AssertIndexRange(row, n_rows());
    AssertIndexRange(column_index, row_length(row));
    AssertIndexRange(comp, n_components);

    const unsigned int warp = row / warp_size;
    const unsigned int lane = row % warp_size;

    if (row < n_internal_dofs_) {
      const unsigned int scalar_offset =
          row_starts_[warp] + column_index * warp_size;
      return offset_type(scalar_offset) * n_components + comp * warp_size +
             lane;

    } else {
      const unsigned int scalar_offset = row_starts_[row] + column_index;

      return offset_type(scalar_offset) * n_components + comp;
    }
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  template <unsigned int n_components>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE offset_type
  SparsityPatternView<warp_size, MemorySpace, shape>::transposed_offset(
      const unsigned int row,
      const unsigned int column_index,
      const unsigned int component) const
    requires(shape == PatternShape::square)
  {
    AssertIndexRange(row, n_rows());
    AssertIndexRange(column_index, row_length(row));
    AssertIndexRange(component, n_components);

    // Compute the transposed index from the (scalar) numbering stored in
    // the sparsity pattern...
    const unsigned int scalar_offset = offset(row, column_index);
    const unsigned int transposed_scalar_offset =
        indices_transposed_[scalar_offset];

    // ... and reconstruct the proper index for a view with n_components:
    const unsigned int j = column_indices_[scalar_offset];

    offset_type transposed_offset = transposed_scalar_offset;
    if constexpr (n_components > 1) {
      if (j < n_internal_dofs_) {
        transposed_offset = //
            transposed_offset / warp_size * warp_size * n_components +
            transposed_offset % warp_size;
        return transposed_offset + component * warp_size;

      } else {

        transposed_offset *= n_components;
        return transposed_offset + component;
      }

    } else {

      return transposed_offset;
    }
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  template <unsigned int n_components>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE offset_type
  SparsityPatternView<warp_size, MemorySpace, shape>::offset_internal(
      const unsigned int row, const unsigned int column_index) const
  {
    AssertIndexRange(row, n_rows());
    AssertIndexRange(column_index, row_length(row));
    AssertIndexRange(row, n_internal_dofs_);

    const unsigned int warp = row / warp_size;
    const unsigned int lane = row % warp_size;

    const unsigned int scalar_offset =
        row_starts_[warp] + column_index * warp_size;

    return offset_type(scalar_offset) * n_components + lane;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  template <unsigned int n_components>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE const unsigned int *
  SparsityPatternView<warp_size, MemorySpace, shape>::
      transposed_offset_internal(const unsigned int row,
                                 const unsigned int column_index) const
    requires(shape == PatternShape::square)
  {
    static_assert(n_components == 1,
                  "Vectorized transposed access to multiple components is not "
                  "yet implemented.");
    AssertIndexRange(row, n_row_starts_ - 1);
    AssertIndexRange(column_index, row_length(row));
    AssertIndexRange(row, n_internal_dofs_);

    const unsigned int warp = row / warp_size;
    const unsigned int lane = row % warp_size;

    const unsigned int scalar_offset =
        row_starts_[warp] + column_index * warp_size;

    // n_components == 1
    return indices_transposed_ + scalar_offset + lane;
  }


  template <int warp_size, typename MemorySpace, PatternShape shape>
  template <unsigned int n_components>
  DEAL_II_HOST_DEVICE_ALWAYS_INLINE offset_type
  SparsityPatternView<warp_size, MemorySpace, shape>::ghost_offset() const
  {
    const auto scalar_offset = row_starts_[n_locally_owned_dofs_];
    return offset_type(scalar_offset) * n_components;
  }


#endif
} // namespace ryujin
